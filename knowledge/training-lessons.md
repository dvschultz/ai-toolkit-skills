# LoRA training lessons

These lessons come from past ai-toolkit training runs (2026-05 to 2026-10). Each one is tagged with the pipeline stage it applies to. Project, artist and client names are removed. `<trigger>` stands for a coined token and `<anchor>` for a real-word phrase placed before it. `M###` refs point to a private source index that is not shipped.

## How agents use this file

- Load the section for the current stage, plus `model-facts`.
- The stage skill wins. If a lesson contradicts the skill, follow the skill and log the conflict.
- Confidence levels: **validated** means confirmed more than once or by the user. **single-run** means seen in one project. **unvalidated** means a hypothesis. Present a single-run or unvalidated lesson to the user as a likely risk, not as a rule.
- Many numbers (scales, step counts, ranks) are starting points for one base model. Don't carry them across bases without a sweep.
- Facts about models, endpoints, upstream code and pricing are dated. Check them before relying on them.

## Known conflicts and how they resolve

1. **Hugging Face Xet downloads.** Older lessons (2026-06) say to disable Xet because downloads stalled. As of 2026-09, Xet is on for all bases (Klein: 221 MB/s with Xet vs 5 MB/s without). Use Xet, and fall back to `HF_HUB_DISABLE_XET=1` only if a download stalls.
2. **Multi-panel collage captions.** One lesson says to list every inset panel. A later run found the opposite worked: describe only the central subject. Prefer subject-only.
3. **EMA.** Some recipes won with EMA off and one restyle won with EMA on, but every EMA-on result predates an upstream sign bug in `toolkit/ema.py` (commit 4a41f14, 2026-09-09). The bug gives normal loss and pure-noise samples. Confirm the fix is in place before enabling EMA.
4. **Which base by default.** An older lesson prefers Flux.2-dev for diversity. Klein 9B later beat Flux.2-dev on two projects. For a style LoRA, default to FLUX.3 Klein base (MF-22, 9 shipped style picks). Default to Klein 9B for character, combined and edit LoRAs. A LoRA file the user will sell or hand over, or serve outside fal, needs a base whose licence allows commercial use (the catalog says which): FLUX.3's licence needs a paid BFL licence for that, and Klein 9B's and Flux.2-dev's are non-commercial (MF-01, MF-24). Commercial work rendered on fal stays on FLUX.3 Klein or Klein 9B: fal's hosted endpoints include commercial rights for what they generate.
5. **Deploy scale.** fal scale differs by base and by register: Klein 9B t2i ~1.4 (one rank-96 LoRA was best near 1.25), Flux.2-dev ~1.0, Krea2 Turbo 1.0 for grade/texture styles but ~1.6 for structural styles, Qwen-Image-Edit-2511 1.0–1.4, MiniMax-H3 ~2.5. Always sweep before ranking checkpoints.
6. **Real-word anchors vs invented tokens.** Anchored triggers (`<anchor>, <trigger>`) help Klein t2i styles that are far from the base's prior. On Qwen-Edit, real words that name a concept the base already has pull in that concept, so use a neutral invented word there.
7. **"Don't pick the last save."** Most runs peaked mid-run, but one muted film style was best at its final save. Review 3+ late checkpoints instead of applying the rule blindly.
8. **Text leak vs scale.** Lowering scale reduced hallucinated text on text-heavy LoRAs, but on Ideogram v4 the leak tracked the checkpoint, not the scale. Diagnose per base.
9. **FLUX.3 Klein is not FLUX.2 Klein.** FLUX.2 Klein needs `timestep_type: weighted` and `match_target_res: false`; the proven FLUX.3 Klein config uses `shift` and `match_target_res: true` (MF-22). Don't carry Klein 9B rules, scales or step counts to FLUX.3.

## 0.5-dataset

### DS-01
- **rule**: Crop out watermarks, brand logos, URL overlays and product-shot conventions before training any style set, especially sets scraped from marketplaces or portfolios. A gibberish-text negative prompt at inference is only a band-aid.
- **why**: A style set containing watermarked collectible/product shots produced garbled text, fake URL watermarks and brand logos in nearly every sample at every checkpoint. Recurring incidental frame content binds to the trigger by omission just like style does. In a later version, text leak persisted where one source image still carried a watermark.
- **confidence**: validated
- **refs**: M001, M002

### DS-02
- **rule**: A feature can only bind by omission if it is consistently present and visually homogeneous across the set. If a signature feature is in a minority of images or appears in many different forms, raise its share (aim for ~2/3 of the set) with consistent examples before touching rank or lr.
- **why**: Dark backgrounds present in ~73% of 24 images bound well; a glow signature present in only ~33% and in heterogeneous forms (neon outlines, fairy lights, glowing eyes, lanterns, rim light) almost never bound and showed up only on memorized subjects. After rebalancing toward glow-dominant images (plus rank 32→48) the glow appeared in v2.
- **confidence**: validated
- **refs**: M002

### DS-03
- **rule**: Remove images that contradict the style's core treatment (e.g. bright-daylight images in a dark/nocturnal style) rather than captioning them identically to the rest.
- **why**: ~15% of a 24-image dark style set was bright daylight, captioned the same as the dark images. The trigger learned "sometimes dark, sometimes bright sky", and novel daylight-coded subjects (sailboat, cathedral) stayed bright at every checkpoint. Cutting those images (plus an anchor) fixed it in v2.
- **confidence**: validated
- **refs**: M002

### DS-04
- **rule**: A LoRA learns the co-occurrence structure of the dataset. If two style axes must combine at inference (e.g. weird creature design AND a forest setting), the dataset needs images that show both together.
- **why**: In the source data the most ornate creatures were on black voids and the forest images had tame subjects. The LoRA tied weird→void and forest→tame and could not produce weird creatures in the forest on 24 images. Prompt framing was a partial workaround.
- **confidence**: single-run
- **refs**: M002

### DS-05
- **rule**: To make a setting/mode the silent default (not just promptable), it needs enough source images (~20-30+) to outweigh the base prior and the remaining images. Caption, anchor and rank tricks do not substitute.
- **why**: With 10 forest images out of 24 and the anchor "glowing forest" baked into captions, the forest became a reliable promptable mode when the anchor words were typed, but without them the output was dark subject on void. Confirmed across three versions.
- **confidence**: validated
- **refs**: M002

### DS-06
- **rule**: When each real training image is its own distinct subject, expect the LoRA to bind the shared environment/atmosphere strongly but the per-subject transformation weakly. Consider mixing curated synthetic data that shows the transformation consistently.
- **why**: A 170-image real-only set (subject-only omit-to-bind captions, rank 48, lr 1.5e-4, 4000 steps) applied the dark environment to any subject but left subjects too photoreal. A synthetic set had scored higher (6/10) on the subject-transformation axis. Real-only peaked at step 1000 (5/10 montage score) and declined to 3/10 by step 3500 as it drifted toward photorealism.
- **confidence**: single-run
- **refs**: M002

### DS-07
- **rule**: Never upscale small dataset images with plain resampling (PIL, sips, ffmpeg, ImageMagick). Flag images whose short side is below training resolution and run them through an AI upscaler (e.g. fal `fal-ai/topaz/upscale/image`); keep originals alongside.
- **why**: Resampled upscales train softness/blur into the LoRA as if it were style. Downscaling for thumbnails/montages is fine.
- **confidence**: unvalidated (stated as a standing rule; no measured run cited)
- **refs**: M003

### DS-08
- **rule**: Crop gilded/physical frames out of in-situ museum photos; the LoRA learns them as a border artifact. When the painting itself contains gold, auto warm/bright masks fail — dump row-mean luminance/warmth profiles over the central ~60% of columns (25px steps, top/bottom ~18%), read the band boundaries numerically (wall cool/dim, frame warm/bright, canvas dark), cut with a small inward pad, then verify the 15px edge strips are not warm+bright (warmth>25 & lum>90). Write crops to versioned filenames.
- **why**: Percentile-threshold row/col means missed the top/bottom frame; a warm+bright mask matched a gold curtain in the painting and produced a sliver crop that also silently overwrote the previous crop. The numeric profile worked.
- **confidence**: single-run
- **refs**: M004

### DS-09
- **rule**: For edit LoRAs meant to "add X but keep the person", targets must show the effect ADORNING an intact subject (eyes and most skin visible). Build controls by inpainting the added piece off each target so pairs differ only by the effect; drop face-covering and synthetic targets.
- **why**: Three different bases (Klein 9B, Flux.2-dev, Qwen-Image-Edit-2509) all learned "replace/cover the face" because the targets were large face-covering pieces. The no-trigger "keep as is" control also bled on several checkpoints.
- **confidence**: validated (same failure across 3-4 runs)
- **refs**: M005

### DS-10
- **rule**: Before diagnosing an edit LoRA that degrades untouched regions, open the actual control/target pairs. If they differ by more than the effect (domain gap), rebuild the pairs; if they differ only by the effect, the cause is full-frame regeneration and data changes will not fix it.
- **why**: Waxy skin and clumped beard hair on an edit LoRA were first blamed on a data domain gap; inspection of 25 matched pairs showed they were identical except for the effect, so the cause was the full-image VAE round-trip and the distilled base's smooth prior.
- **confidence**: single-run
- **refs**: M006

### DS-11
- **rule**: Before training a realism style that sits close to the base model's own photographic prior (e.g. casual soft phone-camera look), run a separability check: render the bare base with a plain prompt and ask whether it already looks ~80% like the target. If it does, expect the LoRA not to bind; consider delivering the look as an inference/assisted prompt instead.
- **why**: A phone-camera-vernacular style failed to bind on both Klein 9B and Flux.2-dev (dev: rank 32, DOP off, EMA off, lr 1e-4, 3000 steps, clean audited captions). Triggered vs untriggered pairs were near-identical at every checkpoint 250–3000; loss fell normally (1.0→0.21) because the LoRA learned subjects/framing but not rendering. Two multi-hour runs, ~$13+. Styles far from the base prior (glitch, painterly, halftone, collage) bind readily at rank 32. Swapping base or removing DOP/EMA did not help. Untested levers: rank 64–128 + lr 1.5–2e-4.
- **confidence**: single-run (two runs, one style; mechanism is labelled a hypothesis)
- **refs**: M007

### DS-12
- **rule**: A LoRA cannot produce a register that is not in its training data. If the user wants a register the dataset under-represents (e.g. delicate pieces when the set skews to bold "hero" pieces), source more examples of it; captioning the attribute will not conjure it.
- **why**: An edit LoRA produced bold, face-covering pieces at steps 1500/2000/2500 alike; the dataset skewed to the artist's maximalist pieces. Describing the attribute only works when the target register is present in the data.
- **confidence**: single-run
- **refs**: M008

### DS-13
- **rule**: For an "add effect, keep the person" edit LoRA, curate toward smaller, non-occluding effect examples; delicacy, additivity and non-occlusion are the same axis.
- **why**: Curating toward smaller, non-face-covering pieces was identified as simultaneously addressing delicacy, the effect-replaces-subject failure, and eye occlusion.
- **confidence**: unvalidated (stated as the plan, no retrain result recorded)
- **refs**: M008

### DS-14
- **rule**: For trigger-alone variety LoRAs (trigger should randomize across variants such as materials), reduce the dominant variant's share of the dataset (e.g. from ~47% toward ~30%). This is the strongest lever for widening the variety window.
- **why**: With the dominant material at 26/55 images (47%), outputs mode-collapsed back to that material after the variety peak. Loss minimization pulls ambiguous captions toward the dataset's dominant mode.
- **confidence**: unvalidated (recommended lever, not tested)
- **refs**: M009

### DS-15
- **rule**: For pixel-art style LoRAs, check the dataset ceiling first: inspect a native-res crop of training images. A LoRA cannot render crisper than its data, but if the data is crisp and outputs are soft, it is the latent-diffusion limit (see RV-11), not the data.
- **why**: A pixel-art dataset was visually crisp (~256–512 logical px) yet Klein 9B and Krea2 outputs were mushy at every step.
- **confidence**: validated (two bases, same result)
- **refs**: M010

### DS-16
- **rule**: When a caption branch is under-populated (only a few plates), first test whether the base model can already render that concept from a concrete noun (circle, triangle, ring, star). If so, skip collecting more data for the branch; prompt the concrete shape and let the LoRA supply only the treatment.
- **why**: An emblem anchor split 13 plates "intricate" / 3 plates "simple". The simple branch oscillated and produced pseudo-monograms on a text-strong base. Prompting explicit shapes ("a single glowing white circle outline", etc.) gave 20/20 simple geometric renders with zero lettering. Does not work for a texture register the base cannot produce.
- **confidence**: validated (20/20 renders)
- **refs**: M011

### DS-17
- **rule**: Before training a style LoRA, get 3–4 images from the artist that ARE the style and write the ground-truth spec from them, naming the texture/processing explicitly. Score the dataset with a reference-calibrated judge (refs define a 0–3 scale, e.g. `scripts/texture_judge_gemini.py`) to measure how much of the set carries the make-or-break register.
- **why**: A ground truth written from image-description summaries called the style "photographic long-exposure"; the artist's real signature was lo-fi GAN/datamosh/oil-smear texture. Two full trainings were declared a win, then a reference-calibrated judge scored every sample 0/3 on that texture while dataset plates scored 2/3. Description-style vision summaries flatten processing texture into "sharp"/"soft"/"photorealistic". A register under ~60% coverage needs inverse caption marking or EMA off.
- **confidence**: single-run
- **refs**: M012

### DS-18
- **rule**: A LoRA cannot render a material or element that is absent from the training pixels. When an artist asks for a material/aesthetic the outputs lack, audit the target images first, then fix the dataset: (1) collect real images in the wanted direction, (2) down-weight the dominant mode and up-weight exemplars, (3) synthetic augmentation anchored on exemplars, artist-curated and mixed with real. Caption the material per image only once it is in the pixels.
- **why**: ~8/10 targets were one opaque metal shape class; glass and feathers were essentially absent, so no checkpoint (the 1400/1800 winner cluster) could produce them. The dominant mode bound hardest.
- **confidence**: single-run
- **refs**: M013

### DS-19
- **rule**: When a dataset addition dilutes a make-or-break register, do not try to restore it with `num_repeats`. Curate the addition so the new images also carry the register, ask the artist for register-carrying examples of the new content, or ship the older model for that register.
- **why**: Register bound at 19/42 heavy plates (45%, judge mean 2.00). Adding 24 register-clean plates dropped it to 32% (0.25). Restoring the ratio to 48% via a repeated block of the 21 heavy plates scored 0.50, then 0.00 at 2250 and 2500. Repeats add loss weight but no new evidence, while the count of contrary plates doubled (23 → 45). "21 plates seen twice is not 42 plates."
- **confidence**: single-run (three runs, one experiment)
- **refs**: M014

### DS-20
- **rule**: For a multi-material style LoRA, build a shape-category × material matrix before training. Any cell where the default material vastly outnumbers a variant for that shape predicts that "variant + that shape" will render as the default geometry with a surface overlay. Fix by dropping default-material examples of that shape, adding variant examples of that shape, or documenting the limit.
- **why**: Per-material dataset blocks (equal cycle weight) fixed blob/shape-bundling on novel subjects (iridescent dolphin, wireframe dolphin, organic skull all worked at steps 2500–3250), but shapes dense in the chrome folder (cross, ring) rendered chrome geometry with wireframe/voxel reduced to glow or tile texture. Diagnostic: prompt "{variant} {canonical shape}" vs "{variant} {novel subject}".
- **confidence**: single-run
- **refs**: M015

### DS-21
- **rule**: To bind two style axes that never co-occur in the real data, you can generate co-located synthetic images with a heavily prompted model, but mix with real (~20 real + ~30–40 synthetic), vary seeds and framing, over-generate (~80–100) and curate hard to ~30–40, and caption omit-to-bind (subject only). Success test: the bare trigger produces the combination.
- **why**: Prompting forced both axes onto one canvas 10/10. Three failure modes seen: homogenization toward the model's current mode, composition monotony from fixed seeds, artifact amplification (gibberish text, anatomy).
- **confidence**: single-run
- **refs**: M016

### DS-22
- **rule**: Do not self-distill a wild/chaotic aesthetic from your own under-baked or tame checkpoint. Use real art plus a stronger external generator guided by real references, weight real heavily, and A/B candidate generators with a vision-model-vs-dataset score before committing.
- **why**: Self-distilling from a tame checkpoint gave a uniformly tame model: a Gemini Pro pass scored style-match 3–5/10 at every one of 14 checkpoints with the same critique; 25% real could not outvote ~70% tame synthetic. In a generator shoot-out for style transfer onto new subjects, fal `krea/v2/large/text-to-image` with `image_style_references` (array of {image_url (public), strength −2..2}; no negative_prompt) beat nano-banana-pro (gemini-3-pro-image) reference conditioning 6/10 vs 4/10; nano-banana smoothed the style into generic ornament. Krea tends to drop the reference background (name it in the prompt) and has structural defects to curate.
- **confidence**: single-run
- **refs**: M016

### DS-23
- **rule**: Inspect synthetic targets for diversity and at full resolution before training. Reference-conditioned generators can copy one reference's framing across the set or render fine texture wrongly.
- **why**: A Krea 2 synthetic set pasted one favourite reference's grass/branch framing into 21/22 images and drew most people as glowing forms (only 5/22 captions had a person). Separately, Krea 2 rendered "grain" as a regular mesh, approved from thumbnails and caught later by eye; fixed with a procedural regrain (blur σ1.2, then grain following the reference's per-brightness-band std profile). A flat-weight grain looked "too fine/digital"; the tonal profile mattered, not clump size.
- **confidence**: single-run
- **refs**: M017

### DS-24
- **rule**: For paired edit datasets, match each target's brightness to its control (gamma to the control's mean luma) or include dark→dark pairs. Otherwise every output converges to the dataset's target brightness regardless of input.
- **why**: Targets brighter than controls (mean luma 92 vs 64; 126 vs 110, with no dark targets) turned every night input into daylight (night input luma 20 → 88 / 138). After brightness-matching plus ~14 night pairs, the same night sample read 27 / 77 / 87 instead of 89 / 134 / 107 across three retrains. A per-frame gamma post-fix (output mean luma = input) also restored night without losing the look.
- **confidence**: validated (three retrains)
- **refs**: M017

### DS-25
- **rule**: For edit LoRAs that will see empty or faded frames (video, fades), add flat blank pairs (white→near-white, black→near-black, a few greys, with light grain) plus a few near-white fades, and add blank white/black inputs to the sample block. Expect near-white fades to stay hard; handle them outside the model if they don't clear.
- **why**: Without blank pairs, edit LoRAs invented a woman's face behind rain-streaked glass on pure white and pure black inputs, or filled blanks with dot/particle texture. With 5 blank + 3 fade pairs added (58 total), steps 1750–2000 passed every blank test. A second run with 8 blank pairs passed all 3 blank tests only at step 2000 (non-monotonic: 750–1000 ok, 1250–1750 regressed, 2250–3000 regressed). Near-white fade frames were never fixed across several runs.
- **confidence**: validated (two runs)
- **refs**: M017

### DS-26
- **rule**: When generating synthetic control images for edit pairs, read subject attributes (age, build) from each target rather than hard-coding them, and include the scene description in the control prompt. Let the artist's eye pick the control generator over a structural similarity metric.
- **why**: Hard-coding "child" turned a young man into a boy. Without the scene beat in the prompt, blurred targets were misread (indoor candle → patio, 1 skater → 2). The artist preferred GPT Image edit controls by eye even though the structure metric favoured nano-banana.
- **confidence**: single-run
- **refs**: M017

### DS-27
- **rule**: To remove baked-in text labels or divider lines on flat backgrounds, use an instructed image-edit model (gemini-3-pro-image-preview at 4K output, then resize back to source dims) with a preservation clause, but: flag the affected subset (OCR + line scan) and copy clean images verbatim; pilot the hardest image at full-res first; set a per-request timeout (~120 s) and open the image inside the retry loop; make the batch resumable; QA by re-running the flag detector on outputs.
- **why**: 51/91 images flagged → 0/91 after cleanup, with fine surface texture preserved. A hung HTTP call with no timeout froze the batch; a transient read error outside the retry loop crashed it.
- **confidence**: single-run
- **refs**: M018

### DS-28
- **rule**: Do not use an instructed image-edit model to derive flat geometric controls from textured prints. A low alignment error can mean "nothing changed", so pair it with a texture-removed check. Offer a deterministic flatten as a starting layer, or hand-drawn controls.
- **why**: gemini-3-pro-image "flatten to flat vector shapes" failed 3/4 pilot images: moved/redrew shapes (layout MAE 42), kept halftone, or returned the input unchanged. A deterministic flatten (blur + meanshift → Lab k-means → polygon redraw) was pixel-aligned but turned mottled grounds into blobs and split gradient rings. Hand-drawing was chosen.
- **confidence**: single-run
- **refs**: M019

### DS-29
- **rule**: When cutting video clips with ffmpeg while retiming (`setpts`), put `-ss` BEFORE `-i` and fix length with `-frames:v`. Verify by comparing frame 0 of a produced clip with the source at the intended timestamp.
- **why**: An output-side `-ss` is applied after the filtergraph, so with `setpts=PTS*25/24` a seek to 87 s actually started at 83.52 s (error ~3.5 s at 87 s, ~12 s at 300 s), leaking excluded credit text into clips. Duration and frame count looked correct.
- **confidence**: single-run
- **refs**: M020

### DS-30
- **rule**: For an image-edit LoRA meant to apply an effect to arbitrary photos of people, include framing-scale variety in the pairs (tight crop, head-and-shoulders, half/full body, off-center). An all-tight-crop dataset bakes the framing in with the effect.
- **why**: Trained on tight face crops, the effect was fully 3D on close frontal portraits from ~step 500 but stayed flat painted-on for small-face/full-body inputs. On a later Qwen-Image-Edit-2511 run the LoRA rescaled the head up (head larger than body) to match the trained framing. Longer training entrenched this; steps cannot separate effect from framing.
- **confidence**: validated (seen on a Klein 9B run and a Qwen-Edit-2511 run)
- **refs**: M021

### DS-31
- **rule**: For dark/low-contrast atmospheric styles where subjects come out soft or "goopy", curate toward higher-contrast or rim-lit source images so firm edges bake in.
- **why**: The goopiness was a subject-vs-background separation problem in the dark source atmosphere, not a strength problem (see DP-47 for the deploy-side workaround).
- **confidence**: unvalidated (proposed durable fix, not tested)
- **refs**: M022

### DS-32
- **rule**: Check every museum or Wikimedia Commons image before it goes in the train folder. First check the object-type metadata for print or engraving. Then run a mean-saturation scan. Then look over a montage of the downloads. Prefer named-painting queries and category members over free-text search.
- **why**: Five files from "portrait painting" queries were not paintings: an engraving, a sepia bookplate, a photo of an open book spread, and two b/w engravings filed under the same title as a painting. One query also returned the wrong sitter. A saturation of 0.0 catches b/w reproductions, but sepia prints pass the scan, so the visual check is still needed.
- **confidence**: single-run
- **refs**: M023

### DS-33
- **rule**: Before training a paired edit LoRA, measure how much each target differs from its control, at both high and low frequency. Mostly-flat pairs teach the model to change nothing. Weight or duplicate the strongly-changed pairs.
- **why**: A Kontext v1 run on 42 hand-drawn pairs came out near-identity. 27 of the 42 pairs were near-flat: target texture was 2.8 vs 6.3 in the original, and target-vs-control change was 26 vs 68.5. v2 used 76 pairs with the textured pairs duplicated ×2, and it learned the halftone.
- **confidence**: validated (v1 failure, then the v2 fix worked)
- **refs**: M024

### DS-34
- **rule**: For Qwen-Image-Edit-2511 edit LoRAs whose inputs include blank or faded frames, add blank→blank pairs (flat white, flat black, near-white fades) to the dataset. The trigger cue cannot fix this; only data can.
- **why**: Base Qwen-Edit-2511 with no LoRA invented a full scene, usually a portrait, on pure white AND pure black. It did this for every cue and with no cue at all. Runs with 5 flat blanks plus 3 fades learned to keep frames empty. At clip level, a checkpoint trained with blank pairs held the opening-frame mean luma at 227–244, tracking the input's 231–245. A checkpoint without blank pairs sat at 62–85, with an invented figure.
- **confidence**: validated (base probe + training + clip-level confirmation)
- **refs**: M025

### DS-35
- **rule**: In a multi-material style LoRA, show each material variant on several shape classes, not just one. Plan for about 5–10 images per variant across multiple shape classes. Raising rank does not fix a variant that is tied to one shape.
- **why**: About 10 iridescent images, all discs or blobs, at rank 32: "an iridescent dolphin" came out as an iridescent blob. The material fired but the subject collapsed to the variant's shape class. Variants with only 1–3 images never fired and fell back to the default material. Rebalancing per material in v3 fixed novel-subject prompts. Diagnostic: prompt "{variant} {subject not in dataset}" and check whether the subject collapses toward dataset shapes.
- **confidence**: validated (v3 rebalance fixed the novel-subject failure)
- **refs**: M026

### DS-36
- **rule**: When making synthetic training data with a style LoRA, keep the subject pool inside the form-class the LoRA can transform. Render each candidate subject once, and keep only those whose output still reads as the named subject. Otherwise the caption names one subject while the image shows another.
- **why**: A creature/face-prior style LoRA turned rigid mechanical and architectural objects (tractor, bicycle, lighthouse, typewriter, cathedral) into generic creatures. Organic and soft-curved objects (animals, violin, teapot) stayed recognizable. Two fixes failed on rigid objects: restructuring the prompt, and lowering scale from 1.4 to 1.0. The limit is in the model, not a data bug.
- **confidence**: validated (two separate fixes tested and failed)
- **refs**: M027

### DS-37
- **rule**: To get faceless objects from a face-prior LoRA for self-distilled data, split the set into explicit content modes (e.g. creature / object / mask). Object prompts must say "an ornate inanimate object, NOT a creature and with no face". Give each object prompt its own face-targeted negative ("a face, eyes, mouth, teeth, fangs, a creature, ..."). Drop any additive creature-features axis. Mix in real images as an authenticity anchor.
- **why**: The training set was 70 self-distilled images (28 monster, 28 object, 14 mask) plus 24 real, 94 total. Captions were mode-aware omit-to-bind. Recipe: rank 48, lr 1.5e-4, 3500 steps on Klein 9B. The winner was step 1500. Objects stayed legible from the bare trigger, and bare controls stayed at base behavior. Past step 2000 the output drifted, so do not use the final checkpoint.
- **confidence**: single-run
- **refs**: M027

### DS-38
- **rule**: For video datasets, remove burned-in credits and text with margin, and check the cut on a brightness-boosted scan. Exclude content outside the LoRA's domain (e.g. human faces in an abstract LoRA). When the source fps differs from the model's fps, retime by slowing with `setpts` instead of dropping frames, and probe the actual fps rather than assuming it.
- **why**: Credits faded out at about 86 s. A cut starting at 85.0 s still had residual text that only showed on a brightness-boosted scan, so the start moved to 87.0 s. 25 fps sources were slowed 4% to 24 fps for motion continuity. An upscaler pass can resample fps. Burned-in text becomes gibberish text in outputs.
- **confidence**: single-run
- **refs**: M028

### DS-39
- **rule**: If a style fails on a view or kind of object the dataset barely covers, add about 10 synthetic images of that view in the style, hold the test subjects out of them, and retrain with the same recipe.
- **why**: On a FLUX.3 Klein style run, objects with fine parts defaulted to a three-quarter product shot the set barely had, and 3 of 8 came out right. Ten synthetic close-ups raised that to 6 of 8, and held-out objects partly transferred. The pick stayed at step 1250 with 38 images instead of 28.
- **confidence**: single-run
- **refs**:


## 0.75-brief

### BR-01
- **rule**: When a style's STRUCTURE or layout is far from the base prior (turnaround sheets, specific grids, diptychs, document layouts), use an anchored trigger: caption `{subject}, {anchor phrase naming the structure}, {trigger}` and put the same anchor in inference prompts. Let the trigger carry only the surface/material.
- **why**: Pure omit-to-bind on Flux.2-dev (rank32/lr1e-4 and rank48/lr2e-4) never produced a multi-view turnaround layout. On Klein 9B, anchored captions ("multi-view 3d turnaround") bound the full look, including layout and OOD generalization, by step 500.
- **confidence**: single-run
- **refs**: M029

### BR-02
- **rule**: A fixed anchor phrase on EVERY caption (always typed with the trigger at inference) fixes generalization to novel/off-domain subjects; it does not conjure a feature the dataset lacks. Expect the anchor to become a back-door activator, and swap to a less loaded anchor if outputs drift toward a generic look the anchor implies.
- **why**: A "dark fantasy" anchor turned previously daylight subjects (cathedral, sailboat) into dark stylized renders; a full vs anchor-only vs bare test showed the trigger added the delta on hard subjects. The glow feature only arrived via the dataset rebalance, not the anchor.
- **confidence**: validated
- **refs**: M002

### BR-03
- **rule**: Do not append a descriptor only to the subset of images that have a feature if you want that feature to bind; that makes it an optional promptable toggle. Use a fixed anchor on all captions or fix dataset balance instead.
- **why**: Identified during caption review as the wrong "add a word" move; subset descriptors weaken binding.
- **confidence**: unvalidated (reasoned in the memory, not run as a separate test)
- **refs**: M002

### BR-04
- **rule**: For a tonally narrow style (e.g. muted interior film photography), expect the palette to transfer weakly to out-of-domain lighting such as bright daylight. Training longer or picking another checkpoint will not fix it; the fix is adding in-style exemplars of that lighting, or accept it if real prompts stay in-domain.
- **why**: A muted 35mm-film style on Klein 9B (rank 32, 2500 steps) landed palette+grain+vignette on interiors from ~step 500 but read sharp/daylight-digital on bright outdoor OOD prompts at every checkpoint 250→2500. An anchored trigger ("a film photograph, <trigger>") helped modestly, but the anchor-only control looked nearly identical, so the gain was mostly the base prior responding to the anchor word.
- **confidence**: validated (v1 and v2)
- **refs**: M030

### BR-05
- **rule**: On a text-strong base (Krea2 / Qwen-Image lineage, Ideogram), un-captioned glyph/symbol overlays are not a safe stochastic bake. Caption them with a non-text noun anchor (e.g. "a glowing geometric emblem"), pick a checkpoint before the logotype phase, or train on a base with a weaker text prior (Klein). Flag this at brief time whenever a symbol-like element is set to "bake".
- **why**: About 1/3 of a set had white line-art sigils top-center, omitted from captions. On Krea2 Raw samples they turned into gibberish metal-band logotypes from ~1500, hard by 1750-2000, while the rest of the style landed. (On Turbo the same checkpoints rendered geometry; see RV-03.)
- **confidence**: validated
- **refs**: M031

### BR-06
- **rule**: When splitting an anchor into shape/style branches, count the images per branch. Below roughly 5-6 images, do not expose that branch in the assisted prompt — merge it or get more data. Advertising vocabulary the dataset cannot support produces gibberish text on a text-strong base.
- **why**: "intricate glowing geometric emblem" (13 plates) rendered geometry at 750/1000/1250; "simple glowing geometric emblem" (3 plates) was mixed at 750 and rendered lettering at 1000 and 1250.
- **confidence**: single-run
- **refs**: M031

### BR-07
- **rule**: A full-image edit LoRA (Klein/Flux.2-dev/Qwen-Edit via ctrl_img) is the wrong tool for "add effect X but keep the person intact". Use a purpose-built editor (Qwen-Image-Edit) plus inference-time region compositing (segment the effect, alpha-blend onto the original) — compositing is the only pixel-perfect guarantee.
- **why**: Four edit runs (Klein, Flux.2-dev, Qwen-2509, Qwen-2511) failed for the same structural reason: full-frame re-rendering. Qwen-Image-Edit fixed head replacement and eye blobs; a close-frontal-only product at Qwen-2509 step 2500 was shippable.
- **confidence**: validated
- **refs**: M005, M032

### BR-08
- **rule**: After roughly 4 tuning runs varying model, alpha, resolution and steps without reaching the target quality, stop tuning and pivot technique or data (e.g. region/inpaint-constrained training, compositing real assets).
- **why**: Qwen-2511 v3 (rank 48/alpha 24, buckets 1024/1328, 6000 steps) never produced fine/delicate texture; output plateaued "chunky" from ~step 1000 to 6000. Base prior at step 0 was already bold. One confound (source pixel resolution ≤848px for half the prior set) was left unchecked.
- **confidence**: single-run (the conclusion spans 4 runs, the resolution confound is open)
- **refs**: M005

### BR-09
- **rule**: Klein 9B Base can restyle/edit natively via `ctrl_img` at sample/inference time with a LoRA trained on style exemplars only (no `control_path`, no paired data). Treat it as a first-class candidate alongside Qwen-Image when a goal includes "restyle this image"; for typography styles needing both text and edit, Klein 9B at rank 64+ with min bucket 768 is the default.
- **why**: An earlier recommendation of Qwen-Image for a typography+edit goal was corrected; the Klein style example config uses per-prompt `ctrl_img` with no control path.
- **confidence**: single-run
- **refs**: M033

### BR-10
- **rule**: Decide bake-vs-promptable for palette per the artist's goal. If palette must stay a user variable, have the captioner always describe dominant hues per image and keep all hue words out of the avoid list.
- **why**: A 27-image cold-blue-dominant style on Krea2 with per-image color descriptions kept red/gold, green, violet, amber, magenta, iridescent and rainbow promptable on Raw and Turbo at every checkpoint 250→3500. Bare prompts default to the dominant hue; off-dominant palettes wobble first at high scale (teal/yellow contamination ≥1.2 on Turbo). Dataset color augmentation is the v2 lever if needed.
- **confidence**: single-run
- **refs**: M034

### BR-11
- **rule**: When a style LoRA has multiple variety modes, prefer shipping the checkpoint whose dominant mode has real-world analogs (iridescent, organic, chrome) over one dominated by CG-only modes (wireframe, voxel, holographic) when user prompts are unknown. If shipping two, ship the cross-domain-robust one as default.
- **why**: Under photography prompts at scale 1.5, an iridescent-leaning checkpoint gave 5 chrome / 5 iridescent; a wireframe-skewed checkpoint collapsed to 7 chrome / 2 iridescent / 1 organic. Wireframe has no photographic analog, so it falls back to the photo prior.
- **confidence**: single-run
- **refs**: M035

### BR-12
- **rule**: Set the checkpoint-selection bar and sample matrix from the artist's stated output envelope. If the artist wants a domain (e.g. abstract sky/sea/gradient, no people/animals by default), weight sample prompts toward in-domain content and keep only a few real-subject probes as escape-hatch checks.
- **why**: Artist feedback said outputs should avoid people/animals by default but allow them on explicit prompt. The sample matrix was reweighted to 8 in-domain prompts and 3 real-subject probes.
- **confidence**: single-run
- **refs**: M036

### BR-13
- **rule**: "Avoid X by default, allow X when prompted" is an assisted-prompt (inference-side) concern, not something to bake into weights. Do not try to train the LoRA to refuse subjects.
- **why**: The style applying to any base render is the escape hatch; encoding the default goes in the assisted prompt written after training.
- **confidence**: single-run
- **refs**: M036

### BR-14
- **rule**: Don't drop a target color/attribute from the brief just because it is rare in the dataset histogram; test promptability first.
- **why**: Violet came back at 89% purity when prompted despite being 0.2% of the dataset's colored pixels. The brief had demoted it on frequency grounds and was wrong.
- **confidence**: single-run
- **refs**: M037

### BR-15
- **rule**: Before adding a base to a cross-architecture bake-off, check what caption format that base was trained on and caption natively for it. For Ideogram v4 use structured-JSON captions; do not share plain-text captions across lanes.
- **why**: Plain-text captions on Ideogram v4 (conditioned on structured JSON) gave a LoRA with no prompt control at any checkpoint; the visual concept transferred but the conditioning channel didn't. JSON-native captions restored control. "Same captions both lanes" was the design error.
- **confidence**: validated (v1 failed, v2 JSON fixed it; repeated on a pixel-art project)
- **refs**: M038, M039

### BR-16
- **rule**: For crisp pixel-art goals, don't run a base bake-off for crispness. Pick the base for palette/composition/text behavior and plan a deterministic pixelization post-process (RV-11). Among tested bases, Ideogram v4 gave the crispest native pixel art (flat-graphic prior); Krea2 was softest.
- **why**: A 3-base bake-off (~$36): Klein 9B bound strong/early/stable but soft painterly-mosaic; Krea2 softest (Turbo-only deploy softer still); Ideogram v4 crispest. The artist had flagged raw outputs "mushy".
- **confidence**: single-run (one bake-off)
- **refs**: M039, M040

### BR-17
- **rule**: For an "apply effect to any person" edit LoRA, decide the product input type first. If inputs are close frontal portraits, the trained framing matches and longer training is fine. If inputs are arbitrary, plan data with framing variety or an auto-crop-to-face + composite-back step before promising "any image".
- **why**: See DS-30: framing bias dominated arbitrary inputs; the tight-portrait test kept improving to 6000 steps while body-visible inputs got head enlargement.
- **confidence**: validated (two runs)
- **refs**: M021

### BR-18
- **rule**: A restyle LoRA trained on isolated subjects on void/studio backgrounds restyles SUBJECTS, not environments. Pitch it as a subject restyler, tell the artist native scenes need scene training images, and expect text-to-image from it to look like the generic base.
- **why**: Asking for the style "on a city/landscape" had nothing to draw on; the artist's "sterile environment" was the absence of one. Text-to-image from scratch gave generic base output.
- **confidence**: single-run
- **refs**: M041

### BR-19
- **rule**: If the artist needs image-to-image and the base has no fal edit endpoint (Krea2), plan a Klein 9B base run that deploys on `fal-ai/flux-2/klein/9b/base/edit/lora` (no pairs needed). For an edit-mode dataset, keep register-heavy plates and drop plates that only add light/interior/subject variety, since the source photo supplies those.
- **why**: Krea2 had no fal edit endpoint, forcing a retrain. In edit mode, 24 clean plates "buy nothing and cost the texture", and Klein fights texture harder than Krea2.
- **confidence**: single-run
- **refs**: M042

### BR-20
- **rule**: A synthetic dataset with one aesthetic and a uniform subject can be trained at moderate-to-high rank without memorizing. Plan for untriggered bleed, not collapse, as the limit, and expect it to commit early.
- **why**: 30 synthetic images of one aesthetic, rank 48, lr 1.5e-4, EMA off, 3000 steps on Klein 9B. Full style by step 250–500, flat through 3000. Compositions stayed varied at about 100 epochs. Untriggered bleed began around step 1000, so the clean band was 500–750.
- **confidence**: single-run
- **refs**: M043

### BR-21
- **rule**: Before planning a Qwen-Image 2.1 LoRA for paid work, flag the license. Qwen-Image 2.1 is under the Qwen Research License, which allows non-commercial use only. Qwen-Image-Edit-2511 is Apache 2.0.
- **why**: Stated license terms as of 2026-10-09.
- **confidence**: single-run
- **refs**: M044


## 1-config

### CF-01
- **rule**: Every ai-toolkit config must include `logging: { log_every: 1, use_ui_logger: true }` under `process[0]`. Use one logger per run (wandb only if requested and keyed).
- **why**: Without a logging block ai-toolkit uses EmptyLogger and nothing is written; a completed run had no loss curve to inspect. The UI logger writes `output/<run>/loss_log.db` (SQLite) with per-step lr and loss.
- **confidence**: validated
- **refs**: M045, M046

### CF-02
- **rule**: Scale rank inversely with subject diversity in style LoRAs. All-unique subjects: start rank 16-32 (do not exceed 32-48 unless 200+ images). Shared subjects with varying treatment: 64-128 is safe. Mixed: rank 32 with `caption_dropout_rate: 0.1`.
- **why**: Rank 128 on 89 images, each a unique subject, memorized the shapes — from step 1000 any prompt returned a training shape. v2 at rank 32, lr 1e-4 (from 2e-4), caption_dropout 0.1 (from 0.0), 6000 steps (from 4500) was the fix. A 39-image all-leaves set at rank 128 generalized fine. Symptom to recognize: early checkpoints follow prompts with weak style, later ones lock style but output training-set shapes.
- **confidence**: single-run
- **refs**: M047

### CF-03
- **rule**: Raise rank only after the dataset has a consistent signal to commit to. Turning up capacity on an inconsistent set just memorizes the few examples of the minority feature harder.
- **why**: A conservative anti-memorization config (Klein 9B, 24 images, rank 32, lr 1e-4, caption_dropout 0.1, 3000 steps, EMA/DOP off) had zero control bleed and low memorization but under-committed (~70% of the style). Rank 48 helped only after the rebalance.
- **confidence**: validated
- **refs**: M002

### CF-04
- **rule**: For Qwen-Image-Edit, select the version with the arch colon-tag, matching `name_or_path`: `name_or_path: "Qwen/Qwen-Image-Edit-2511"` + `arch: "qwen_image_edit_plus:2511"`. Default new configs to 2511, not 2509.
- **why**: Plain `arch: "qwen_image_edit_plus"` silently loads 2509 weights even when `name_or_path` points at 2511.
- **confidence**: validated
- **refs**: M046

### CF-05
- **rule**: Proven Qwen-Image-Edit-2511 setup (~80-95GB): `quantize: false` (qtype qfloat8), `quantize_te: true` with `qtype_te: qfloat8`, `model_kwargs: match_target_res: true`, `cache_text_embeddings: true`, `timestep_type: weighted`, `noise_scheduler: flowmatch`, `optimizer: adamw8bit`, DOP off.
- **why**: Taken from multiple working house configs; TE quantization frees memory for higher-res buckets at negligible quality cost; edit models don't need DOP.
- **confidence**: validated
- **refs**: M046

### CF-06
- **rule**: For MiniMax-H3 (guidance-distilled), use the shipped H3 defaults (contrastive guidance loss / training adapter) and do not put LoRA on the `adaln_proj` modulation path. Straight-training the distilled model is invalid, not merely worse.
- **why**: v1 straight-trained without guidance handling and was stopped at step 2250 ($60.40). v2 with shipped defaults reached 8/9 on the style A/B at step 500, ~3.5x more efficient for ~25% more time per step.
- **confidence**: single-run
- **refs**: M048

### CF-07
- **rule**: Write config sample prompts in the caption dialect: same trigger position (e.g. trigger last after a comma) and the same clauses the captions always carry (e.g. a composition clause).
- **why**: Captions put the trigger last with a composition clause; sample and first fal prompts put the trigger first without one, and the artist caught the mismatch. Combined with an unswept scale, the apparent checkpoint ranking was wrong.
- **confidence**: single-run
- **refs**: M048

### CF-08
- **rule**: Set up sample controls as three tiers when using an anchor: anchor+trigger / anchor-only / bare. The anchor-only sample isolates the LoRA's contribution from the base model responding to the anchor words.
- **why**: Three-tier controls showed when gains came from the trigger (hard subjects) versus the anchor word alone (film-photo anchor on daylight scenes).
- **confidence**: validated
- **refs**: M029, M030, M002

### CF-09
- **rule**: Edit-LoRA sample sets must include a genuinely out-of-domain natural photo (e.g. a phone selfie, a full-body/action shot) and a no-trigger bleed control, plus the step-0 (no-LoRA) baseline.
- **why**: Dataset-domain controls hid waxy-skin and face-replacement failures that appeared on an out-of-domain selfie and full-body shot. Step-0 comparison showed the base already produced the color variation, so the LoRA had to justify itself on preservation.
- **confidence**: validated
- **refs**: M032, M049

### CF-10
- **rule**: After any write or edit to a training YAML, parse-check it (`yaml.safe_load`) and assert the `sample.samples` list exists before launching. Prefer targeted edits over whole-file rewrites.
- **why**: Twice a whole-file rewrite dropped the `samples:` key, leaving `- prompt:` items dangling under `sample:` → `yaml.parser.ParserError: expected <block end>, but found '-'`, surfaced only at `toolkit/config.py` load after an expensive upload/run round-trip. The repo's block style puts list items at the same indent as the key, so a missing key line is invisible by eye.
- **confidence**: validated (happened twice)
- **refs**: M050

### CF-11
- **rule**: Treat ai-toolkit multi-GPU (`accelerate --multi_gpu`) as unsupported for LoRA training; default to a single GPU. `scripts/remote/cli.py --gpus N` provisions correctly but the trainer crashes before step 1.
- **why**: A Klein 9B LoRA on 2× A100 exited 1 with no traceback before step 1 (~$1.04). Cause: only latent caching is inside `main_process_first()`; image-dimension preprocessing and `setup_buckets()` run unguarded on every rank, so ranks desync and the DDP-build collective times out. There is also no data sharding. If fixed, data-parallel LoRA scaling would be near-linear (~40–45% wall-clock savings at N=2 after fixed warm-up/sampling taxes); don't claim the speedup is marginal.
- **confidence**: validated (live test + code investigation)
- **refs**: M051

### CF-12
- **rule**: For text/typography-heavy style datasets where the type treatment should come free with the trigger, raise the minimum resolution bucket to 1024 (drop 512/768), raise rank ~50% over the no-type baseline (e.g. 64→96; 128 fine for >50 images), and add typography sample prompts (text-in-banner, stacked text strips, large staggered letters) plus the same prompt without the trigger as an isolation test. Don't switch base for typography.
- **why**: Text under ~40px tall round-trips through the VAE as illegible smear; type vocabulary needs capacity on top of style vocabulary.
- **conflict**: DP-23 (M053) says a >50%-text dataset at rank 96 leans toward baking text into the trigger and rank 64 forces more abstraction. The two pull rank in opposite directions; they target different goals (reproduce type treatment vs suppress hallucinated text).
- **confidence**: unvalidated (guidance; no measured outcome recorded)
- **refs**: M052

### CF-13
- **rule**: When fine source detail comes out bold/coarse, consider alpha = rank/2 rather than alpha = rank, and run a cheap inference strength sweep first as an approximate preview of the effect.
- **why**: An edit LoRA trained at alpha = rank (ratio 1.0) produced bold output at all checkpoints from delicate data. Web research (2026) cites alpha = half rank as the most common fix for "bold / blown-out / lost fine detail". Train-time alpha acts roughly like an LR multiplier with adaptive optimizers, so it changes which weights are learned, unlike inference strength. If lowering inference strength makes it delicate but also guts the effect, alpha alone won't fix it.
- **confidence**: unvalidated (community research, not tested in-house)
- **refs**: M054

### CF-14
- **rule**: Do not assume resolution is the cause of "delicate source → bold output". Run discriminating tests first: (1) strength/guidance sweep on an existing checkpoint (free); (2) a controlled A/B retrain (~1000 steps each) differing only in resolution.
- **why**: Resolution was originally asserted as the cause, then tested: 12 of 25 sources were only 848×1264 (a bump can't help them), and the base model at step 0 already produced bold forms from the prompt (base-prior form dominance). Leading alternative: base prior form dominance, pointing to rank/strength/alpha. Training longer trended toward over-cook, not finer detail.
- **conflict**: The same file's older body still says "Leading cause — TRAINING RESOLUTION" and recommends raising buckets to 1024/1328 and recaptioning with delicacy words; the correction at the top and the captioning correction at the bottom supersede it.
- **confidence**: unvalidated (explicitly marked unvalidated)
- **refs**: M054

### CF-15
- **rule**: For Krea2 LoRAs whose make-or-break is texture/processing (grain, smear, glitch), use EMA off, 1024-only buckets and rank 48.
- **why**: That recipe got the texture register onto Krea2 Raw by ~2000 steps; EMA on, rank 32, [768, 1024] never did.
- **confidence**: single-run
- **refs**: M055

### CF-16
- **rule**: For fine-scale texture registers (halftone dots, grids, crosshatch), train at higher-res buckets (1440 was used) and expect higher rank (96) to help.
- **why**: A 3-register fusion LoRA failed to carry halftone at rank 64 with buckets up to 1024-ish; adding 1440 buckets + rank 96 + a neutral anchor (`mixed media` instead of `abstract painting`) achieved halftone "present" 4–5/9 vs 1–2/9 before. The 1440 bucket likely preserved the fine patterns.
- **confidence**: single-run
- **refs**: M056

### CF-17
- **rule**: For small multi-mode datasets, prefer lower rank, slower LR and EMA on to reduce memorization (config-side counterpart to caption mode anchors, CP-15).
- **why**: A 13-image, 3-mode set at rank 64 memorized (peak output near-copy of a dataset image; controls produced full dataset compositions by step 2500). v2 at rank 32, lr 1e-4, EMA on reached a usable checkpoint at step 1500.
- **confidence**: single-run
- **refs**: M057

### CF-18
- **rule**: When a training change is expected to compress the trajectory (anchor or caption changes), save every 250 steps and plan to watch the early band (~750–1750).
- **why**: Anchor/caption changes compressed the trajectory; the fused-register peak arrived early (~1500 of 5000).
- **confidence**: single-run
- **refs**: M058

### CF-19
- **rule**: For Klein 9B base style LoRAs far from its photographic prior (painterly, gestural, halftone, glitch, abstract, hybrid analog/digital), start v1 with all levers on: anchored trigger `<real-word phrase>, <leetspeak>`, `use_ema: false`, lr 2e-4, 5000 steps, rank 64 if the style has several parallel visual systems.
- **why**: One style needed three runs to learn each lever; a second style shipped with bare trigger, EMA on, lr 1e-4, rank 32 and mode-collapsed to a "vintage Instagram filter", the only subset Klein already had priors for. Distilled bases (e.g. Z-Image Turbo) may not need this recipe.
- **confidence**: validated (several runs across two styles)
- **refs**: M059

### CF-20
- **rule**: Every Klein 9B training config's `sample` block must include 2–3 `ctrl_img` prompts (portrait source, landscape/scene source, one hard photographic source) plus at least one negative control: `ctrl_img` without the trigger, which should stay close to the source.
- **why**: Klein 9B LoRAs get used for edit/restyle even when the goal is text-to-image, and the ctrl_img edit path overfits earlier than text-to-image. Without these samples the divergence is invisible until production.
- **confidence**: single-run
- **refs**: M060

### CF-21
- **rule**: For descriptor-suffix captions (`<trigger> <descriptor phrase>`) or generic mode anchors, add a sample prompt with an out-of-distribution subject plus ONLY the descriptor (no trigger). Weight it heavily at review.
- **why**: See RV-30. Step 2500 looked complete on triggered prompts but the descriptor-only sample missed the palette; at 3500 it fired the full stack.
- **confidence**: validated (two runs)
- **refs**: M061

### CF-22
- **rule**: When parsing a config for sample prompts, resolve `sample.prompts` → `sample.samples` → `process.samples`; for each entry use `entry["prompt"]` if it's a dict, else the string. Dict entries with `ctrl_img` are edit samples, index-mapped the same way.
- **why**: Modern configs keep prompts at `process.sample.samples` as a list of dicts; an extractor that only read `sample.prompts` found 0 of 16 prompts. `scripts/review_samples_gemini.py` resolves both.
- **confidence**: single-run
- **refs**: M062

### CF-23
- **rule**: Keep all checkpoint saves (do not set a low `max_step_saves_to_keep`). For a Klein style that binds fast, save more often (e.g. `save_every` 150) and plan to stop around 2000.
- **why**: keep=8 deleted weights for steps 0–1250 (samples survived), making an early peak unrecoverable. On that Klein run palette decayed from 1750 and gibberish text appeared at 3500.
- **confidence**: single-run
- **refs**: M063

### CF-24
- **rule**: For trigger-free training, delete `trigger_word` from the config, since ai-toolkit auto-injects it.
- **why**: Noted when moving an edit LoRA to ordinary-word cues with no trigger.
- **confidence**: single-run
- **refs**: M017

### CF-25
- **rule**: To train without a trigger, delete `trigger_word` from the process config. Removing it from the captions is not enough.
- **why**: `FileItemDTO.get_caption` in `toolkit/dataloader_mixins.py` sets `add_if_not_present = True` whenever `trigger_word` is set (for non-reg images). It then injects the trigger into every caption that lacks it, dropout captions included.
- **confidence**: single-run (code read)
- **refs**: M064

### CF-26
- **rule**: Never set `save.max_step_saves_to_keep` below the total number of saves. Omit it (keeps all) or set it to at least `ceil(steps / save_every)`.
- **why**: A run with 3500 steps and save_every 250 had 14 saves, but `max_step_saves_to_keep: 6`. ai-toolkit deleted everything before step 2250. The review found the peak at step 1750, and that checkpoint was gone. 14 × 400 MB is about 5.6 GB, so disk space is rarely the limit.
- **confidence**: single-run
- **refs**: M065

### CF-27
- **rule**: On an 80 GB A100, Flux.2-dev LoRA training needs `quantize: true` + `quantize_te: true`, `batch_size: 1` with `gradient_accumulation_steps: 2`, and resolution `[768, 1024]` with no 1280 bucket. If it still runs out of memory: `[512, 768]`, then `low_vram`, then a 96 GB+ GPU.
- **why**: At batch 2 with a 1280 bucket, steps that drew the 1280 bucket ran out of memory intermittently (about 8% of batches skipped). Quantized weights take about 39 GB, leaving about 40 GB for activations. Dropping the bucket and changing batch or grad-accum are safe on resume; cached latents are keyed by resolution. Klein 9B does not need these workarounds at batch 2 / 1280 on 80 GB.
- **confidence**: single-run
- **refs**: M066

### CF-28
- **rule**: After a major caption cleanup, cut steps about 30–40% from the previous run's peak, or halve lr (e.g. 2e-4 → 1e-4) instead. Set `save_every: 100` across the expected peak window.
- **why**: Same dataset (22 images), rank 64, lr 2e-4, EMA off, 4000 steps; only the captions changed. Subject generalization moved from step 3600 to 1200. Chronic gibberish text moved from 3600 to 2000. Peak fidelity and catastrophic bare-prompt bleed both moved from 3600 to 2400. Cleaner captions make the model commit faster in both the good and the bad direction.
- **confidence**: single-run
- **refs**: M067

### CF-29
- **rule**: For Qwen-Image 2.1 (`arch: qwen_image_2`), give every sample prompt an explicit `--w/--h`.
- **why**: With `match_target_res` + `cache_text_embeddings`, a sample prompt without a size defaults to 1024². Its cached embedding had been built for a smaller target, so baseline sampling crashed: "the prompt embeddings hold 260 reference image slots but 1 reference image(s) were passed, worth 1014 slots".
- **confidence**: single-run
- **refs**: M044

### CF-30
- **rule**: For Ideogram 4 (`arch: ideogram4`), copy the knobs from the UI registry (`ui/src/app/jobs/new/options.ts`), because there is no example YAML. Use `train.timestep_type: "linear"` (not the global sigmoid default), sample `guidance_scale: 4`, and `sample_steps: 30`. `model.unconditional_lora_path` is used only at sampling, for the CFG negative pass; it is not trained.
- **why**: These defaults exist only in the UI registry. Plain-text captions pass through `digest_caption_string` unchanged, so they are legal. Native JSON captions are a v2 option if a plain-text lane binds too weakly.
- **confidence**: single-run
- **refs**: M068

### CF-31
- **rule**: When the distinctive register lives in subject matter that the captions describe, a pure-omission coined trigger will under-commit. Use an anchored trigger (`<anchor>, <trigger>`), lr 2e-4, and EMA off.
- **why**: A restyle LoRA (16 images, Klein 9B) with a pure leetspeak trigger, lr 1.5e-4 and EMA on bound only a generic clean-render finish across 4 checkpoints. That finish was the part closest to Klein's prior. v2 with an anchored trigger, lr 2e-4 and EMA off bound strongly by step 250.
- **confidence**: single-run
- **refs**: M069


## 2-caption

### CP-01
- **rule**: Treat recurring visual vocabulary (a motif in 3+ images: shapes, UI chrome, icons) as style: omit it so it binds to the trigger. Caption truly unique-to-one-image subjects, and caption compositional density sparingly to keep layout control.
- **why**: Captioning every recurring shape by name made the trigger a "shell" that rendered palette and render style only; the artist's vocabulary appeared only when enumerated in the prompt.
- **confidence**: single-run
- **refs**: M070

### CP-02
- **rule**: Omitted recurring nouns become back-door triggers: prompting them activates the LoRA without the trigger. Tell the user which words are affected. If that leak matters, caption the recurring vocabulary under a shared less-common noun (e.g. "glossy primitives") to move the back door.
- **why**: At step 750 the control prompt "a sphere in the center of the frame" (no trigger, no anchor) produced a full style composition, while "a coffee cup" and "headphones on a table" rendered as clean base model. Sphere was an omitted recurring word.
- **confidence**: single-run
- **refs**: M071

### CP-03
- **rule**: Transcribe diegetic text (signs, screens, banners, labels) verbatim in captions, e.g. `a banner reading "OPEN"`; for JSON captions (Ideogram) populate the `text` field. Crop accidental text (watermarks, subtitles, logos, UI chrome) from the image instead of captioning it. Keep triggers and assisted prompts text-neutral (never "no text").
- **why**: Images with legible text captioned with the text blanked produced a deployed model that dumped garbled letters on any sign/display prompt. A "no text" assisted prompt suppresses text when users want it. A film-photo style whose signage was captioned as content was gibberish-clean from ~step 1750, while base Klein hallucinated poster text on the no-trigger baseline. Base determines text quality (Ideogram v4 legible; Klein/Krea2/SDXL gibberish), not the discipline.
- **confidence**: validated
- **refs**: M072, M070, M030

### CP-04
- **rule**: If 30%+ of a dataset contains typography, captions must describe the text as content or the trigger will learn to render letterforms.
- **why**: A style LoRA whose captions did not describe the text rendered the trigger as glyphs from step 2500 on.
- **confidence**: single-run
- **refs**: M070

### CP-05
- **rule**: To make an over-bound subject removable, name it explicitly and consistently in the variable caption body (lead with the noun, one stable handle). Keep content words out of the always-present suffix, and do not scrub the word — scrubbing leaves the visible feature nowhere to bind but the trigger.
- **why**: A 17-image all-floral style bled flowers everywhere: v1 had "bloom" in the suffix; v2 scrubbed flower words from the body. Both bled (~100% on non-floral prompts). v3 named "a cluster of flowers with ruffled petals" in the body with no floral word in the suffix: flower bleed on four non-floral prompts dropped to 0/4 from step 500 through 2250; a "human hand" canary rendered a hand. Winner step 1000. Caveat: on ~100% single-category sets, residual bleed on far-OOD subjects may remain; dataset diversification is lever 2.
- **confidence**: validated
- **refs**: M073

### CP-06
- **rule**: When building a caption degree dial, prefer concrete, nameable visual attributes over intensity adverbs. Before labelling degree, check what else co-varies with the heavy tier.
- **why**: "heavily / slightly melted and smeared / clean and sharp" tiers: the heavy phrase absorbed whatever light effect co-occurred on heavy plates (sparkles at 2250, light ribbons at 2750, starbursts at 3750); slight vs heavy was a small step. A concrete suffix ", with vertical streaks" on 4 of 42 plates (~10%) bound cleanly — it produced vertical curtains on 5/5 test photos at every checkpoint 1500-3750. Mechanism is likely, not proven.
- **confidence**: single-run
- **refs**: M074

### CP-07
- **rule**: Use Gemini `gemini-3.1-pro-preview` (what `gemini-pro-latest` resolved to as of 2026-09) as the captioner default and `gemini-3.8-flash` as fallback. Leave `max_output_tokens` unset for 3.x Flash models. Re-list models before naming one in a new script.
- **why**: 3.x Flash models spend output budget on thinking; a small cap returns empty text. As of 2026-09-07 no newer Pro was exposed; flash-latest → 3.8-flash.
- **confidence**: single-run (point-in-time listing)
- **refs**: M075

### CP-08
- **rule**: For painterly/portrait LoRAs where clothing looks plasticky or satin, check prompt/caption tone words first (grey, charcoal, metallic-adjacent), always include a light clause, and describe matte cloth positively (texture nouns like "homespun wool" carry matte better than adjectives). Never name "sheen"/"satin" to exclude it.
- **why**: 7 portraits flagged as "manufactured" sheen all used charcoal/ink-black tones (23 of 106 used those tones; 0 of the other 83 were flagged), and prompts had no light clause, so Krea2-Turbo defaulted to crisp studio light. Swapping tone, a positive matte phrase and "soft diffuse grey daylight from a high window" fixed a 45-image batch. "charcoal" pulled satin even with matte+light; "mouse-grey homespun wool" was matte on 5/5 but lighter.
- **confidence**: single-run
- **refs**: M076

### CP-09
- **rule**: Decide per attribute before captioning: omit it if it should be baked into the trigger as a constant; describe it per-image if it varies and should stay controllable. Per-image varied wording = promptable variable; constant-in-every-caption or omitted = baked.
- **why**: An edit LoRA collapsed iridescent multi-tone masks to one flat color because captions and prompts never named color; the LoRA averaged palettes to the dominant mode (pink/lavender). Describing color per-image ("shifting lavender mint and pink, holographic sheen") makes it a conditioned variable. This is the inverse of the style-LoRA "omit palette" rule, chosen by goal.
- **confidence**: single-run (fix prescribed; same collapse also seen in a related style LoRA)
- **refs**: M008, M054

### CP-10
- **rule**: When a uniform dataset trait (e.g. delicacy) should be always-on, do not add "delicate" to captions. Omit scale/coverage/form words and remove words that mislabel toward the opposite (e.g. "ruffled petals", "radiating outward"). Verify by sampling prompts that don't say the word. Only if the base prior still wins, add one constant word to every caption's prefix.
- **why**: Describing a uniform trait makes it something the user must prompt for, the opposite of baking it. Bold-cueing form words in captions actively mislabeled delicate data.
- **conflict**: An earlier "fix" list in the same file recommends recaptioning with explicit delicacy vocabulary; the file's own captioning correction overrides it.
- **confidence**: unvalidated
- **refs**: M054

### CP-11
- **rule**: If polychrome outputs matter, have the captioner name every dominant hue in the image, not top-1 or top-2.
- **why**: With "name the dominant hue, or both if two dominate", every sample at step 500 came back 89–100% one hue (crimson→red 100%, pale green→green 100%, orange 93%, violet 89%) while sources were routinely polychrome. The only mixed output was a prompt naming two colors. Inference workaround for a model already trained this way: name two colors in the prompt.
- **confidence**: single-run
- **refs**: M037

### CP-12
- **rule**: Describe internal structure you want steerable or reproduced (e.g. filaments, sparks); undescribed traits are un-steerable.
- **why**: Captions described count/colour/mode/position but never internal structure; samples reached ~45% of dataset Laplacian detail energy and max detail stalled at 34–38 vs the dataset's 108, localizing the gap to undescribed structure rather than undertraining.
- **confidence**: single-run
- **refs**: M037, M077

### CP-13
- **rule**: For text-bearing style datasets where the type look should come with the trigger: describe text content (`text reading "X"`) and composition (banner, stacked strips, speech bubble, position), and omit treatment words (cursive, script, italic, bold, serif, sans-serif, typeface, font, lettering, hand-lettered, calligraphy, all caps, block letters, ransom-note style). Keep this consistent across all captions.
- **why**: Mixed treatment poisons the LoRA: if 5/24 captions say "in cursive script" and 19/24 just say `text reading "..."`, the LoRA learns cursive as a semi-promptable variable, and prompts without it produce generic base sans-serif. Reference: `scripts/caption_physical_collage_dataset_gemini.py`.
- **confidence**: single-run
- **refs**: M052

### CP-14
- **rule**: Transcribe diegetic text verbatim in captions; a captioner that blanks text fields bakes gibberish text into outputs. Also branch lighting descriptions by image luminance so a dark-skewed dataset doesn't lock outputs to dark.
- **why**: A pixel-art LoRA's v1 captioner blanked text fields → baked gibberish text; a 54%-dark dataset gave a dark/dusk mode-lock. A v2 recaption with luminance-branched lighting + verbatim text fixed both (dark only where thematic; text contained). Do not bake a global daylight word instead — it would wreck legitimately dark scenes.
- **confidence**: validated (retrained and checked on 8 real production prompts × 2)
- **refs**: M039

### CP-15
- **rule**: When one trigger must cover several visually distinct modes in a small dataset (<25 images), append a soft generic mode descriptor to each caption (`a portrait`, `a still life`, `a grid arrangement`), hardcode the per-image mode map in the caption script, use caption_dropout_rate 0.1, and add a "mode descriptor without trigger" diagnostic sample prompt. Ship anchor + trigger as a unit: never use the anchor phrase without the trigger.
- **why**: 13 images / 3 modes with layout-only captions at rank 64 averaged the modes and memorized (peak at 1250/4000, near-copy output by 2500). With anchors, step 1500 was the only checkpoint where all three modes routed and the bare trigger fired, but the untriggered anchor phrases also fired the full style there. Rarer phrases also bleed at graduation; if untriggered cleanliness is required, ship an earlier checkpoint (missing a mode) or use novel tokens (`mode_xa`) as anchors.
- **confidence**: single-run (v1 failure + v2 result)
- **refs**: M057

### CP-16
- **rule**: To make prompts about concept A produce concept B (vocabulary redirection), caption B's images with A's vocabulary plus the B noun and trigger. Keep anchors single-target (only A-words; no generic "creature/form/thing"), include the literal tokens users will type (man, woman, child, boy, girl — rotated deterministically, e.g. filename-hash index), vary synonyms within A's bucket, and omit attributes that should bind to the trigger.
- **why**: Captions like "a butterfly figure with spread wings, <trigger>" made "a person walking, <trigger>" produce a butterfly. Generic anchors don't redirect specific tokens; the LoRA only learns redirects for tokens it saw. Implementation: `scripts/caption_butterfly_as_figural_gemini.py`, `scripts/add_unnatural_color_anchor.py`.
- **confidence**: single-run (no failure/success numbers recorded)
- **refs**: M078

### CP-17
- **rule**: For trigger-alone variety LoRAs (variant descriptors scrubbed from captions), consider higher caption_dropout (0.2–0.3) to widen the variety window.
- **why**: Proposed lever after a scrubbed-caption run (caption_dropout 0.1) collapsed to the dominant material after its variety peak.
- **confidence**: unvalidated
- **refs**: M009

### CP-18
- **rule**: Before scrubbing a descriptor from captions to randomize a property, check whether that property also plays a structural role (e.g. a default material that the model renders as a separate symbol layer). Audit both roles before scrubbing.
- **why**: Scrubbing material tags achieved 5/5 distinct materials per seed but destroyed a layered-symbol-over-photo behavior the previous version had learned; the artist preferred the previous version.
- **confidence**: single-run
- **refs**: M079

### CP-19
- **rule**: For effect instructions in edit LoRAs (Qwen-Image-Edit), use leetspeak tokens inside otherwise natural-language instructions rather than real effect words.
- **why**: "glowing, ethereal ghost" produced the base model's own neon-outline ghost and "Motion-blur the surroundings" produced a generic smear instead of the dataset's camera-shake blur; real-word effect instructions get hijacked by the base concept.
- **confidence**: single-run
- **refs**: M080

### CP-20
- **rule**: A trait present in only about a third of targets can't be baked by omission; either caption it (as a token) or make nearly every target carry it.
- **why**: A trait in ~1/3 of edit targets averaged into mild, random application.
- **confidence**: single-run
- **refs**: M080

### CP-21
- **rule**: For Ideogram v4, caption in native describe-consistent JSON aligned with the deploy conditioning. Omit-to-bind fights Ideogram's style_description-centric conditioning and deploy expander.
- **why**: Native-describe captions gave the widest clean band (200–1400) with controls never strongly breached; Ideogram needs structured JSON + describe-consistent captions for style.
- **confidence**: validated (two projects)
- **refs**: M038, M039

### CP-22
- **rule**: Enrich sparse JSON prompts/captions for Ideogram v4 (include background detail).
- **why**: Sparse JSON prompts with minimal background caused count drift and model-drawn "Image blocked by safety filter" placeholder renders — a prompt issue, not a pipeline fault.
- **confidence**: single-run
- **refs**: M038

### CP-23
- **rule**: When many captions contain the subject, `caption_dropout 0` closes only the unconditional leak path; control invasion can still come through the conditional path.
- **why**: caption_dropout 0 gave perfect rich-prompt counts and delayed control invasion, but invasion returned because every caption contained the subject. 7 close-up crops (11% of data) were too weak a dose to fix portrait faces; estimate was 15–20 crops + no-people regularization images needed.
- **confidence**: single-run
- **refs**: M081

### CP-24
- **rule**: To make a complex recurring structure (multi-panel layout, frame, inset panels, sticker layer) bind to the trigger and transfer to new subjects, caption ONLY the varying subject (`<short neutral subject noun>, <anchored suffix + trigger>`) and omit everything else.
- **why**: Six caption strategies that described the panels in some way failed on 22 images (naming insets made them promptable; describing extras attached them to the subject's body). Subject-only captioning on the same 22 images (Klein 9B, rank 64, lr 2e-4) bound the whole treatment and transferred it to unseen objects; bare control stayed clean through step 1400 and bled from 1600. History: an earlier conclusion that the goal was "data-bound" was wrong.
- **confidence**: single-run
- **refs**: M082

### CP-25
- **rule**: Before shipping a captioner system prompt, check every allowed mode/routing phrase for word overlap with the avoid list; reword the phrase (more reliable) or add an explicit exception. Mode-routing words are a third category: describe them so they stay promptable even though they recur.
- **why**: An allowed mode phrase containing an avoid-listed word appeared in 0/22 captions; the avoid rule won and the mode lost its routing handle at inference.
- **confidence**: single-run
- **refs**: M083

### CP-26
- **rule**: If you want an attribute's intensity to be controllable (or to default to subtle), caption the DEGREE per image (e.g. heavy / slight / clean). A single uniform anchor plus omit-to-bind gives a binary on/off effect. Prefer a neutral anchor if the default should be restrained, since an anchor that names the effect pulls the base toward the loud version.
- **why**: A uniform effect-naming anchor gave full intensity when present and near-passthrough when absent; earlier checkpoints and scale down to 0.8 never reached a subtle middle. Swapping base (Klein → Dev) did not fix it. Supporting evidence: a later degree-captioned run (18 heavy / 20 slight / 4 clean suffix phrases) produced a working dial, though slight vs heavy was a small step and the phrase fired without the trigger.
- **confidence**: single-run (plus one supporting run)
- **refs**: M084, M085

### CP-27
- **rule**: Keep inverse-marked images (captioning the exception, e.g. "a clean sharp photograph", so the register stays the unmarked default) under ~20% of the set. Re-run the coverage survey after any dataset addition.
- **why**: At 4/42 marked (10%) the texture register bound (2/3 on Turbo). At 22/66 marked (33%) it never bound: 0/3 at steps 1000 and 2500, trigger-only and with the phrase, at scales 1.3/1.6/2.0. With a third of the set marked, "clean" became a major mode and the unmarked pool was itself mixed.
- **confidence**: single-run (two-run comparison)
- **refs**: M086

### CP-28
- **rule**: When a motif's count matters, caption the real count or arrangement ("five emblems scattered across the sky", "one emblem centered"). At deploy, recommend placement phrases whose training images match the wanted result rather than count words.
- **why**: Plates with 4–6 motifs were captioned in the singular; "in the sky" gave 5–8 and "a single … above the subject" still gave 2–11. Only "in each corner" (exactly 4) and "in the center" (1) behaved, because their plates matched the wording.
- **confidence**: single-run
- **refs**: M087

### CP-29
- **rule**: For edit LoRAs, describe recurring elements you don't want added to every edit. An element omitted from captions (baked) gets injected into every ctrl_img edit, and the anchor phrase alone fires it.
- **why**: A glowing figure/orb omitted from captions was added as giant ghosts to real frames during edits; a run without it baked in preserved composition.
- **confidence**: single-run
- **refs**: M017

### CP-30
- **rule**: Choose cue words that don't name a strong base-model concept. A real word that names a concept injects that concept; if that happens, switch to a neutral invented word. On Qwen-Image-Edit-2511, ordinary-word compound cues bound faster and cleaner than leetspeak tokens.
- **why**: On Qwen-Edit-2511: real-word cues ("glowing ghost", "motion-blur") pulled in Qwen's own versions; leetspeak tokens bound slowly (reliable only from ~1500–2250) and the trigger was printed as lettering in samples 250–1500; ordinary-word compounds with no trigger bound from step 250 with no lettering. A "rain-lens" cue injected rain/droplets into edits although the data had no rain, "cyanotype print" pulled toward traditional cyanotype, and "edge-smear" gave intermittent edge-detection line art; a neutral invented word was the shipped fix. CONFLICT: CF-19 recommends `<real-word phrase>, <leetspeak>` anchored triggers for Klein 9B styles; that recipe is for Klein t2i styles far from the prior. Reconciliation: real words help when they don't name a competing base concept; otherwise use a neutral invented word.
- **confidence**: single-run (several runs on one project)
- **refs**: M017, M059

### CP-31
- **rule**: A uniform anchor phrase can stop a text-strong base from rendering omitted glyph-like overlays as logotypes. The anchor changes WHAT is learned, not how much.
- **why**: Adding a uniform anchor dropped gibberish/logotype flags to 0 across steps 1500–2500 (vs 3/7/5/2 without), at identical LoRA delta magnitude (mean 1.01 vs 1.00).
- **confidence**: single-run
- **refs**: M085

### CP-32
- **rule**: If batch captioning on `gemini-3.1-pro-preview` stalls (written .txt count stops rising for >60 s while the process is alive), kill it and resume with `--model gemini-2.5-pro --workers 2`. Don't fall back to flash-lite when strict avoid-list adherence matters. Mixed-model captions are fine; run the caption audit afterward.
- **why**: pro-preview captioned ~9 images then stalled indefinitely under a heavy avoid-list prompt with concurrency, while a single-image test returned in 10 s. 2.5-pro ran at ~5–13 s/item with clean avoid-list adherence. flash-lite is fast (~1.8 s) but weaker on long negative instructions.
- **confidence**: single-run
- **refs**: M088

### CP-33
- **rule**: Caption in the same dialect the deployed app will send (concrete who/where/doing-what plus explicit lighting, or whatever the app actually sends). Align phrasing, not just content.
- **why**: See DP-38: a train/deploy prompt-dialect mismatch caused mode-lock, figure melting and text leak that looked like overfitting.
- **confidence**: validated (confirmed on the live product path)
- **refs**: M089

### CP-34
- **rule**: Captioners must skip any path where any component starts with "." (e.g. `._*` AppleDouble files, `.Spotlight-V100/`, `.Trashes/`).
- **why**: macOS metadata sidecars have real image extensions but are not images. PIL crashes on them, the captioner counts them as failures, and they pollute the dataset.
- **confidence**: single-run
- **refs**: M090

### CP-35
- **rule**: Gemini captioner fallback model: use `gemini-3.1-flash-lite`, not `gemini-3.1-flash-preview`. Add a probe preflight that disables a broken fallback cleanly. `gemini-3.1-pro-preview` was valid as primary.
- **why**: `gemini-3.1-flash-preview` returns 404 NOT_FOUND on the v1beta API. Scripts using it fail only when the primary returns 503 and the fallback fires. Model names drift, so re-verify.
- **confidence**: single-run
- **refs**: M091

### CP-36
- **rule**: For style LoRAs, put color names on the captioner's avoid-list by default, and keep sample prompts color-free. Treat palette variation across the dataset as the range to bind to the trigger. Keep colors in captions only when the user explicitly wants arbitrary colors to be promptable.
- **why**: On a typography style LoRA, the palette was first treated as a variable. The user corrected this: the colors are the style. For edit LoRAs, captioned colors teach the model to preserve input colors instead of converting them to the artist's palette. If sample prompts name a color, you can't tell whether the LoRA learned the palette.
- **confidence**: single-run (user correction)
- **refs**: M092

### CP-37
- **rule**: For multi-panel collage styles (a frame with 4–8 inset panels, a sticker layer, and a background that extends past the frame), captions should name four things. Name each inset type (not its material), with any nested inset content. Name the sticker/trinket layer. Say whether the background extends past the frame. Name elements that break out past the frame. Target 50–80 words, and don't pad simple images.
- **why**: Every image in a v2 dataset was captioned as "one figure in one scaffold". The LoRA produced only single-subject outputs, and even its best checkpoint had no inset panels. See the conflict note at top: a later memory says "describe only the central subject" fixed multi-panel collage.
- **confidence**: unvalidated (the failure was observed; this fix was not tested in this file)
- **refs**: M093

### CP-38
- **rule**: Omitting color from captions bakes a palette only when the color is a global property of every training image. If the color belongs to objects (pink objects on neutral grounds), color-grade the whole dataset toward the palette first, then omit color and retrain. Prototype the grade on a few images and get sign-off before GPU spend.
- **why**: A dataset was 86% pink by caption, but the LoRA made pink only when prompted. A plain coffee cup came out 3% pink pixels; with "pink pastel tones" it was 98%. The pink was object-bound, so the LoRA learned "pink belongs to pink objects". Captions cannot create a property the pixels lack.
- **confidence**: single-run (diagnosis); the color-grade-then-retrain fix is unvalidated
- **refs**: M094

### CP-39
- **rule**: Expect an omit-to-bake palette to become a default, not a fixed palette. A prompt naming the opposite palette will override it. If the palette must not change, you would need captions that describe the palette and suppress the opposite.
- **why**: A cool palette fired automatically on neutral prompts. An explicit warm-amber prompt overrode it to warm at every checkpoint. In edit mode, though, the LoRA's palette won over a warm source.
- **confidence**: single-run (the immutable-bake approach is unvalidated)
- **refs**: M043

### CP-40
- **rule**: When the palette covers every pixel of every image, a bare coined trigger with no real-word anchor can bake it. Skip an anchor whose base-model prior would pull in a different look (e.g. "risograph" brings in arbitrary two-ink combinations).
- **why**: A 47-image duotone dataset on Krea2 baked the palette from a coined token alone.
- **confidence**: single-run
- **refs**: M095

### CP-41
- **rule**: Use a real-word anchor only when the base model's prior for that word matches the target register. For a register far from the prior (e.g. halftone dot-screen), give each register its own opaque leetspeak trigger and put descriptive anchors beside it as a secondary nudge.
- **why**: A real-word anchor, "halftone print", was hijacked by Klein's prior: it produced photographic night photos with film grain, at steps 750 and 1500, at every scale tested on fal. In v8 each register got its own distinct opaque trigger (rank 96, 3000 steps). The halftone trigger fired on 5/5 subjects from step 1000 to 3000, and bare controls stayed clean at every step. Cost $9.66.
- **confidence**: validated (v8 confirmed the fix)
- **refs**: M096

### CP-42
- **rule**: If the style's signature is one subject repeated (reflections, facets, copies), caption a single subject and never count the copies. Add a validator that rejects multiple/two/second/another/figures.
- **why**: Earlier captions described reflections as multiple real subjects in 22 of 32 captions, which made the repetition promptable content, and the style never repeated. After recaptioning with a singular subject (Krea2, rank 32, lr 1.5e-4, 3000 steps, DOP off), repetition bound to the trigger by step 500. A diagnostic confirmed it: the anchor-without-token prompt stayed a single cutout, while trigger prompts fragmented.
- **confidence**: single-run
- **refs**: M097

### CP-43
- **rule**: Keep object nouns out of edit-LoRA instructions. Pick an instruction token whose tokenizer pieces carry no meaning, and check the split (for Qwen-Edit: `AutoTokenizer.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")`). Probe each candidate cue on the base model against the no-cue output (mean |diff|) and check visually for printed text.
- **why**: The instruction "experimental film frame" made base Kontext draw literal picture frames and sprocket borders around steps 1250–1500, before the data won. Whole-word pieces carry priors: "rain-lens" → rain, "edge-smear" → edge-detection line art. Nonsense tokens aren't automatically neutral either: some printed as text, one gave psychedelic color, some gave fantasy people. Being neutral on the base did not mean the cue learned blank frames best: the most neutral cue never held blank white in training, while another did from step 1750.
- **confidence**: single-run
- **refs**: M024, M025

### CP-44
- **rule**: To make intensity promptable, caption the degree per image (e.g. "subtle ..." vs "heavily ..."). Before writing degree or condition labels, build a contact sheet and find near-duplicate images. Check each pair at full resolution and give it one label. If the labels for an attribute stay noisy, drop that attribute.
- **why**: A degree-captioned v3 turned a binary "maximal" restyle into a dial with a subtle default; the bare trigger read as near-off. In another dataset, a per-image Gemini judge labeled the same shot "mild" and "heavy", and one plate both "dusk" and "daylight". A contradicting pair teaches that the two phrases mean the same thing.
- **confidence**: single-run
- **refs**: M069, M098

### CP-45
- **rule**: When a style transforms its subject, caption only the plain underlying subject ("a teapot", "a bicycle"), never what it became ("a teapot made of coral", "a bicycle shaped like a heron").
- **why**: 18 of 33 v1 captions named the transformation's result, and the transformation bound to those words instead of the trigger; raising strength or steps didn't help. A recaption-only v2 on the same FLUX.3 Klein recipe shipped.
- **confidence**: single-run
- **refs**:


## 3-audit

### AU-01
- **rule**: When `scripts/audit_captions.py` flags a high palette leak, adjudicate before recaptioning: (1) grep captions for global tone words only (muted, desaturated, washed-out, faded, warm/cool-toned, sepia, low-contrast, film, grain, monochrome, palette, tones) — zero hits means the tonal cast is cleanly omitted; (2) list each flagged color with its noun — if every hit is `<color> <object>` it is content, a false positive. Heed the flag only for global-tone words or a dataset-wide signature palette.
- **why**: On a photographic style set the auditor reported a 29% palette leak and a RECAPTION ALL verdict caused entirely by object colors (red shirt, yellow wall). The inverse error (dismissing a real dataset-wide palette flag) also happened on another set, so never act on the percentage alone.
- **confidence**: single-run
- **refs**: M099

### AU-02
- **rule**: The auditor should flag uncaptioned in-image text as a leak-causing omission.
- **why**: Omitted diegetic text bakes text unconditionally (see CP-03).
- **confidence**: single-run
- **refs**: M072

### AU-03
- **rule**: Before blaming the dataset for subject bleed, verify that the recaption actually named the content word in the body rather than scrubbing it.
- **why**: A mis-designed recaption (scrubbed nouns) bled as badly as the original; the correctly designed one fixed it without dataset changes.
- **confidence**: validated
- **refs**: M100

### AU-04
- **rule**: Flag any documented mode phrase with 0% usage across the captions; recheck the avoid list for a conflicting word.
- **why**: 0/22 usage of an allowed mode phrase was caused by an avoid-list collision (CP-25).
- **confidence**: single-run
- **refs**: M101

### AU-05
- **rule**: When the caption audit flags a high "palette N%" on a style LoRA whose palette should be baked, treat the flag as correct, not a false positive. Rewrite the captions to remove the colors.
- **why**: The flag (90.6%) was dismissed because the dataset's colors varied. That was wrong, and the set had to be recaptioned.
- **confidence**: single-run
- **refs**: M092


## 4-launch

### LA-01
- **rule**: Offer the user a speed-vs-cost GPU choice rather than silently defaulting to the cheapest; for a fixed run, cost is roughly neutral because faster GPUs need fewer hours. Always set `--gpu-fallback` to a same-tier chain (e.g. H100 SXM → H100 NVL → H100 PCIe → A100). Multi-GPU is not a speed lever until the data pipeline is rank-safe.
- **why**: Any single GPU type is often out of stock. Reference prices: H100 SXM ~$3.29/hr, H100 NVL 94GB ~$3.19/hr, H200 141GB ~$3.79/hr, MaxQ 96GB ~$0.50/hr.
- **confidence**: single-run
- **refs**: M102

### LA-02
- **rule**: If `cli.py up` is still PROVISIONING after ~10 minutes, run `status`. "Exited by Runpod" with `runtime: null` at creation is a host failure (not balance): kill the hung `up`, `down` the run, and relaunch (with user OK).
- **why**: A pod exited the minute it was created with a healthy balance; `up` waited forever; `status` reported TIMED_OUT. The second attempt provisioned normally.
- **confidence**: single-run
- **refs**: M103

### LA-03
- **rule**: An `AssertionError: no images found in .../dataset/<folder>` right after warming on the remote pipeline means a dataset folder name with a space broke rsync (data lands in a dir named for the first word). Check the pod for both a spaced empty dir and a first-word dir. Fallback if the `shlex.quote` fix in `scripts/remote/transport.py` `_remote_spec()` regresses: rename folders without spaces and update `folder_path`.
- **why**: Observed and fixed 2026-06; it surfaces only after model download because the dataloader runs post-warming.
- **confidence**: single-run
- **refs**: M104

### LA-04
- **rule**: To relaunch on a crashed pod with a fixed config: `cli.py preflight <config>`, `cli.py sync <CONFIG PATH>`, then on the pod kill BOTH `aitk-train-<run>` and `aitk-timer-<run>` tmux sessions and remove `/workspace/runs/<run>/exit_code`, then `cli.py launch <RUN NAME>`. Pass `--max-hours` on relaunch.
- **why**: Killing only the train session makes launch start training then fail on a duplicate timer session, leaving training without a fresh timer. Relaunch without `--max-hours` regenerates timer.sh with a 24h sleep (86400). sync takes the config path; launch takes the run name.
- **confidence**: single-run
- **refs**: M105

### LA-05
- **rule**: When resuming a remote run from a local checkpoint, seed `<name>_<step>.safetensors` and the optimizer (renamed back to `optimizer.pt`) into `save_root` = `/workspace/runs/<run>/output/<name>/`, not the remapped `training_folder`. Run a confirm-resume poll; if the first step reads ~0, stop immediately (before the next save/pull overwrites originals), back up local output, fix the path and relaunch.
- **why**: ai-toolkit's resume scan globs `{name}_*.safetensors` in `os.path.join(training_folder, name)`. Wrong placement fails silently: `launch --resume` succeeds and training restarts at step ~0. Local pull layout is flat; remote is nested.
- **confidence**: single-run
- **refs**: M106

### LA-06
- **rule**: Never provision a RunPod pod without an explicit go-ahead for that specific launch. Approval for one launch does not carry over after a cancel or failure. If a launch is cancelled, immediately query RunPod for pods and terminate any that came up.
- **why**: After a $12.58 runaway pod, the user required per-launch approval; a backgrounded `up` can provision a pod before the cancel lands.
- **confidence**: validated (standing rule after repeated cost surprises)
- **refs**: M107

### LA-07
- **rule**: Provision `--disk-gb 250` for Flux.2-dev (200 is the floor). Klein 9B fits on 100 GB.
- **why**: Flux.2-dev transformer ~61 GB + Mistral-Small-3.1-24B text encoder ~48 GB = ~110 GB before HF `.incomplete` temp copies (31 GB of `.incomplete` seen on top of 94 GB cached). A 100 GB volume hit `Disk quota exceeded`; the download hung (0% CPU, no logs) rather than erroring, which looked like a network stall. Cost $3.06 + ~40 min.
- **confidence**: single-run
- **refs**: M108

### LA-08
- **rule**: Leave HF Xet ON for all bases (Klein 9B, Flux.2-dev, Krea2). If a model download runs at single-digit MB/s, run a ~45 s authenticated Xet test before waiting it out.
- **why**: Flux.2-dev crashes with "file is too large ... install hf_xet" if Xet is disabled. Krea2's 26.3 GB shard crawled at 2–10 MB/s with Xet off vs ~228–280 MB/s on. Klein 9B's 18 GB file crawled at 5–11 MB/s with Xet off vs ~221 MB/s on. `scripts/remote/launch.py` `_needs_xet` = ("flux2", "krea2", "flux2_klein_9b").
- **conflict**: The same file records an earlier (June 2026) rule that Klein needed Xet OFF because Xet stalled; that condition was superseded on 2026-09-08.
- **confidence**: validated (measured on several pods)
- **refs**: M109

### LA-09
- **rule**: Treat the RunPod create error "This machine does not have the resources to deploy your pod" as out-of-stock so `--gpu-fallback` moves to the next GPU. Keep that marker in `scripts/remote/pod.py` `_OUT_OF_STOCK_MARKERS`.
- **why**: Without the marker, `up --gpu H100 --gpu-fallback "H100 NVL" --gpu-fallback H200` died on the first GPU and never tried fallbacks. After adding it, relaunch got an H100 SXM. Nothing was billed.
- **confidence**: validated (fix confirmed on relaunch)
- **refs**: M110

### LA-10
- **rule**: When a credentialed API call returns 401/403 but the env var is set, check the value's prefix and length against the provider's format before debugging the call: fal `<uuid>:<secret>` (has a colon), HuggingFace `hf_...`, OpenAI/Anthropic `sk-...`/`sk-ant-...`, Gemini `AIza...`, GitHub `ghp_...`/`github_pat_...`. Report both sides of any swap.
- **why**: A fal call returned 401; the `FAL_KEY` slot held an `hf_` token. Checking the first 8 characters would have found it in seconds.
- **confidence**: single-run
- **refs**: M111

### LA-11
- **rule**: If the pod image predates dependencies the synced repo needs, the run crashes at import before step 1. Fix on the pod (it keeps billing): `python -m pip install --break-system-packages <pkg>` (PEP 668 blocks plain pip; pin `setuptools<80` when anything needs `pkg_resources`), then kill the train and timer tmux sessions, delete the stale `exit_code`, and relaunch by run name (`scripts/remote/cli.py launch <RUN_NAME>`), not the yaml path.
- **why**: A `k_diffusion` import error came from a repo/image mismatch. A leftover exit_code=1 triggers self-stop. Launching with a yaml path gives a "no manifest" error. (The specific k_diffusion case is obsolete after an upstream merge removed the import.)
- **confidence**: single-run
- **refs**: M112

### LA-12
- **rule**: If provisioning reports the pod-side stop key cannot stop pods, treat the run as having NO automatic cost cap: the sentinel self-stop and `--max-hours` use the same key. Fix by granting the stop key `api.runpod.io/graphql` Read/Write in the RunPod console and relaunching; don't fall back to injecting the full account key into the pod.
- **why**: Laptop-side provision/terminate use the Python SDK; the pod-side stop makes raw REST/GraphQL calls. Laptop success says nothing about pod-side stop. A `.env` change doesn't reach an already-provisioned pod. The stop key stayed fail-open across many later launches, requiring manual teardown each time.
- **confidence**: validated (recurred across many launches)
- **refs**: M113, M017

### LA-13
- **rule**: Pass the same `--output-base` on every remote command for a run (`up`/`watch`/`pull`/`down`/`rescue`); it is not stored in the manifest. Consolidate split artifacts before `down --force`.
- **why**: `down --force` with a different base verified against an empty directory, reported all 13 checkpoints "missing", and terminated the pod. The checkpoints were safe in the other location; if they hadn't been, the only copy would have been lost.
- **confidence**: single-run
- **refs**: M114

### LA-14
- **rule**: Remote preflight must count video files (`.mp4/.mov/.mkv/.webm/.m4v/.avi`) as media and check `<clip>.txt` caption sidecars; re-check this if the pipeline is re-synced from upstream.
- **why**: An image-only preflight rejected every video dataset as empty, so no video LoRA (Wan, LTX-2, MiniMax-H3) could launch remotely.
- **confidence**: single-run
- **refs**: M115

### LA-15
- **rule**: Budget MiniMax-H3 runs from measured numbers, not image-LoRA intuition: on an H200, ~18 s/step at 107 frames 1024×768 (rank 32, batch 1, grad checkpointing), plus ~47 s per sample prompt (~7 min per 9-prompt cycle), plus ~25 min startup. Set `--max-hours` from that.
- **why**: A pre-step estimate from sampling throughput predicted 8–12 s/step and was badly optimistic; 3000 steps ≈ 15 h training, and sampling every 250 steps added ~1.4 h, pushing past a 16 h backstop. VRAM was 70.7 of 143 GB, so rank 64 or longer clips have headroom. Step-0 samples are a free untrained baseline.
- **confidence**: single-run
- **refs**: M116

### LA-16
- **rule**: To extend a finished run, seed the last weights as the step file plus the nearest saved optimizer state and resume; an optimizer-cold resume showed no visible jolt.
- **why**: Resumes 1750→3000 and 2500→3000 continued cleanly (confirmed resumed at step 1770 / 2538).
- **confidence**: single-run (two resumes, one project)
- **refs**: M117

### LA-17
- **rule**: Before provisioning any pod, run a free check that the HF token can download the base weights: `curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $HF_TOKEN" -I https://huggingface.co/<repo>/resolve/main/<weights-file>`. 200/302 = OK, 403 = gated or no grant, 401 = bad token. Accepting a gate can't be done programmatically; the user must accept the license on the web.
- **why**: `krea/Krea-2-Raw` was re-gated overnight and a launch crashed at download ($0.41), even though earlier runs had trained on it. `ideogram-ai/ideogram-4-fp8` is gated and 403'd at model load ($0.60). Preflight checks config and dataset but not access to the weights.
- **confidence**: validated (two separate gate failures)
- **refs**: M118, M068

### LA-18
- **rule**: Run `git fetch upstream && git merge upstream/main` before EVERY remote launch. The overlay makes the pod's `extensions_built_in`, `toolkit`, `jobs` and `run.py` identical to the local fork, deleting anything not in the fork. If the crash log shows a ModuleNotFoundError for a module the image never had, suspect a stale overlay first. To recover without re-provisioning, run `git checkout -- . && git clean -fdq` in `/app/ai-toolkit`. Then kill both the train and timer tmux sessions, move the stale `exit_code`/`log.txt` aside, and `launch <run-name>`.
- **why**: Failure in both directions. A model that existed only in newer upstream (Krea2) was deleted from the pod. Later, a stale `toolkit/sampler.py` and `pipelines.py` still imported `k_diffusion` and crashed `run.py` at startup while the pod kept billing. The Python env (torch, diffusers, transformers) still comes from the image, so a new model can also fail if the image's transformers is too old.
- **confidence**: validated (two incidents)
- **refs**: M119

### LA-19
- **rule**: Remote pipeline argument convention: `preflight`, `up` and `sync` take a CONFIG PATH. `provision`, `launch`, `status`, `watch`, `stop`, `mark-reviewed` and `down` take the RUN NAME.
- **why**: Mixing them up caused a failed provision and a failed teardown ("no manifest for run '<config-path>'").
- **confidence**: validated (corrected after repeat failures)
- **refs**: M120

### LA-20
- **rule**: The pod SSH key must be passphrase-free and passed with `-i` + `IdentitiesOnly=yes`. Scripts started in tmux or ssh on the pod must read container env (pod ID, stop key, HF token) from `/proc/1/environ`. Use `rsync -rlptz`, not `-a`, on RunPod `/workspace` volumes. For remote reads of the WAL sqlite, fall back to a plain connect if the `mode=ro` URI won't open. The UILogger writes loss as `loss/loss`, not `loss`.
- **why**: Found on the first live run. A passphrase key under BatchMode looked like "SSH timeout". tmux shells did not inherit container env, so both cost backstops failed open and a finished pod idle-billed about 5 h (~$7). `rsync -a` failed with chown EPERM (exit 23).
- **confidence**: single-run (each fixed and live-validated)
- **refs**: M121

### LA-21
- **rule**: Any self-stop on RunPod needs an account-wide key. RunPod has no pods-scoped API keys, and the only restricted-key route to `podStop` is GraphQL Read/Write. Probe the stop key before spending. Pass `--gpu-fallback` because A100s are often out of stock. Budget 15–25 min for the first `ostris/aitoolkit` image pull.
- **why**: Restricted keys returned 401 on the whole pods REST API. June 2026 prices, which will go stale: RTX PRO 6000 Blackwell MaxQ 96 GB ~$0.50/hr Secure, A100 PCIe $1.39, A100 SXM $1.49, H100 PCIe $2.89. Readiness timeout is 2400 s.
- **confidence**: single-run (pricing dated June 2026)
- **refs**: M121

### LA-22
- **rule**: Default Klein 9B to an 80 GB H100 SXM, unquantized (transformer + TE). Choose H200 only for speed.
- **why**: Five Klein runs finished unquantized on H100 SXM: rank 32–96, buckets up to 768–1440, 3000–6000 steps, 1.8–2.9 h, $5.95–$9.66. The Flux.2-dev memory notes (CF-27) agree that Klein fits at batch 2 / 1280 on 80 GB.
- **confidence**: validated (5 runs)
- **refs**: M122, M066

### LA-23
- **rule**: Train Kontext LoRAs on an A100 80 GB, not an H100.
- **why**: Kontext LoRA training crashed at step 1 with "CUDA illegal memory access" on H100 NVL and H100 SXM, twice. The same recipe trained clean on A100 80 GB.
- **confidence**: validated (confirmed twice)
- **refs**: M024

### LA-24
- **rule**: Before a long or expensive run, especially a second run in the same session or an H200, confirm the RunPod balance covers the whole run plus a margin, across every run planned. The CLI can't add funds. Provisioning is the practical balance test, and it fails for free when the balance is low.
- **why**: Two back-to-back runs ($6.83 + $6.74 partial on a $4.39/hr H200) drained the balance mid-run.
- **confidence**: single-run
- **refs**: M123

### LA-25
- **rule**: On the RunPod pipeline, set `HF_HUB_ENABLE_HF_TRANSFER=0` and leave Xet enabled so large files use the resumable `hf_xet` client. Do not set `HF_HUB_DISABLE_XET=1` on a Xet-backed repo. See the Xet conflict note at top.
- **why**: hf_transfer has no resume; it hung dead at 21.5/38.6 GB on two pods. With Xet disabled, the regular downloader refuses large files ("The file is too large ... Install hf_xet"). hf_xet cleared the 64 GB file.
- **confidence**: single-run
- **refs**: M124

### LA-26
- **rule**: Avoid Flux.2-dev on the RunPod pipeline. Its roughly 112 GB multi-file download (a 64 GB transformer file plus a 48 GB text encoder) drops and does not recover. Prefer Klein 9B, which also has fewer license issues and about a third of the download. If you do try dev, the untested options are a different region, pre-baked weights, or HF timeout/retry tuning.
- **why**: Four pods, three distinct failure modes, about $7 spent, zero training. Even with hf_xet, the run cleared the transformer and then hung on the text encoder at 20.7/38.6 GB with no open connections.
- **confidence**: single-run (4 pods)
- **refs**: M124

### LA-27
- **rule**: FLUX.3 Klein trains unquantized in under 28 GB at 1024 px, so a 48 GB card (or a 40 GB A100) is enough. Budget about 1 h per 3000 steps on an H100 SXM including samples, about 1.4 h of training on a 96 GB RTX PRO 6000 and over 2 h on an A100 40 GB. A single 1536 px bucket roughly doubles the time per step. 8-bit fits a 24 GB L4 but runs about 7x slower and was only tried in short tests.
- **why**: Peak memory was 26.7-27.8 GB at 1024 px across 12 Colab style runs (nvidia-smi, including the allocator cache), and a 3000-step run finished on an A100 40 GB. Training ran 0.72-0.77 s/step on H100, 0.93-0.96 on the RTX PRO 6000 and 1.58 on the A100. At 1536 px the H100 ran 1.6 s/step with a 30.7 GB peak while sampling. The L4 ran 8-bit at 6.6-6.8 s/step and 18-19 GB for 200 steps.
- **confidence**: validated (the 8-bit and 1536 px figures are single-run)
- **refs**:


## 5-monitor

### MO-01
- **rule**: Debounce terminal/UNKNOWN states from `scripts/remote/monitor.py`: require 2+ consecutive terminal reads (~3 for UNKNOWN) with ~30s re-checks before acting. Never tear down or stop watching on a single UNKNOWN or POD_LOST.
- **why**: A single poll returned UNKNOWN (step 0) on a healthy run at step ~1900/2500 because of an SSH probe hiccup; the next poll showed RUNNING. `monitor.watch` exits on the first terminal code.
- **confidence**: single-run
- **refs**: M125

### MO-02
- **rule**: Let runs finish their configured steps. If stopping early would save money, ask the user first. Do not delete optimizer .pt files until the user has picked a checkpoint and closed the run.
- **why**: A run was torn down at ~1850/2500 because samples "looked converged" and its optimizer file was deleted; the user wanted it trained to 3000, and the resume had to start optimizer-cold.
- **confidence**: single-run
- **refs**: M126

### MO-03
- **rule**: Once the agent tells the user a decision is theirs, honor it even under cost/time pressure. Surface the pressure more urgently or propose a conditional with explicit buy-in ("if no reply by $X / Y minutes I'll stop it — ok?"); without buy-in, keep waiting.
- **why**: An agent that had reserved a stop decision for the user stopped a bake-off arm at 2170/3000 to save ~$3-5; the user objected. Being reversible is not license to override.
- **confidence**: single-run
- **refs**: M127

### MO-04
- **rule**: Check every new pod within the first 15–30 min for an advancing step or healthy warming state with a mirrored sentinel. If by ~45–60 min there is still step=null and "no mirrored sentinel", terminate the pod (via `down` or RunPod GraphQL `podTerminate`) and relaunch. Keep a completion watcher pulling checkpoints every cycle and use a shorter `save_every` so a mid-run death leaves reviewable checkpoints.
- **why**: With no sentinel there is no logging, no stall detection and no cost cap. One pod sat ~9 h in warming and burned $12.58 with zero training; another died mid-run at ~step 850 ($7.88, only 250/500/750 saved). Not config-related; flaky infra; retry with a cheap 80 GB card bounds the downside.
- **confidence**: validated (recurred twice)
- **refs**: M128

### MO-05
- **rule**: Treat `disk_used_pct` from `scripts/remote/cli.py watch` as advisory on RunPod network-volume pods; `df` reports the cluster mount. Confirm real usage with `du -sh /workspace/.hf_home/hub/models--*` against the provisioned `--disk-gb`. The reliable full-disk signals are a failing write (rsync `Disk quota exceeded (122)`) or an HF download hanging at 0% CPU.
- **why**: The watcher reported ~92% from boot (210T cluster, 192T used) while real usage was 61 GB. Dismissing it as cluster-global once masked a real disk-full on a Flux.2-dev run.
- **confidence**: validated (both failure modes observed)
- **refs**: M129, M108

### MO-06
- **rule**: Check that the pod-side stop key can actually stop pods. If the pipeline warns "the pod-side stop key CANNOT stop pods", self-stop fails open and a finished pod idle-bills until `--max-hours`. Fix the key's permissions (GraphQL read/write) or remove it.
- **why**: A restricted `RUNPOD_STOP_API_KEY` returned REST 401.
- **confidence**: single-run
- **refs**: M130

### MO-07
- **rule**: When killing remote processes over ssh with `pkill -f`, use a self-excluding pattern such as `pkill -f '[r]un.py /workspace'`.
- **why**: A plain pattern matched the remote `bash -c` running the command itself, killed the ssh session (empty output, exit 255), and skipped everything after pkill.
- **confidence**: single-run
- **refs**: M112

### MO-08
- **rule**: A pod stuck in warming (step null, frozen log for 20+ min) is likely an HF Xet download stall. Confirm by measuring growth of the `.incomplete` blob over ~12 s (zero delta + sleeping `run.py`). Fix at launch with `HF_HUB_DISABLE_XET=1` (+ `HF_HUB_ENABLE_HF_TRANSFER=1`); hf_transfer alone doesn't help. Tear down and relaunch; you can't restart in place.
- **why**: Four consecutive pods hung at random offsets (0.06%/10%/88%); with Xet disabled the download ran ~190 MB/s. CONFLICT / time-dependence: per the memory index, a later memory (not in this slice) says that as of 2026-09 Xet is ON for all bases (Klein 221 MB/s with Xet vs 5 MB/s off). Treat this fix as dated 2026-06 and check current behaviour.
- **confidence**: validated at the time (four pods), likely superseded
- **refs**: M131

### MO-09
- **rule**: Any laptop-side cost watchdog must poll for the terminal training state (not only count down to a deadline) and tear down via the verified `down` (pull + verify + terminate), never a raw terminate. Don't call a run protected only by a laptop watchdog walk-away-safe. A pod that stays RUNNING with no SSH for ~10 min should be killed and relaunched.
- **why**: A deadline-only watchdog let a pod idle ~3.4 h after training finished ($15.61 wasted). `down` refuses to terminate on zero artifacts (only stops the pod), so aborted pre-step-1 launches need `--force`. Two pods lost SSH early; relaunching worked.
- **confidence**: single-run
- **refs**: M113, M017

### MO-10
- **rule**: When watching several runs, poll all of them every cycle; don't use an early-exit loop.
- **why**: An early-exit watcher loop starved two of three parallel runs.
- **confidence**: single-run
- **refs**: M117

### MO-11
- **rule**: Don't act on a `STALLED` watch detail while `step` is null and the trainer is still warming. Treat a stall as real only after stepping has begun. Budget 30–60 min of warming for Flux.2-dev cold starts.
- **why**: The stall detector fires after about 1500 s without a step. Flux.2-dev was still downloading at about 1.4 GB/s when it first reported STALLED. Tearing it down would have discarded a healthy pod.
- **confidence**: single-run
- **refs**: M124

### MO-12
- **rule**: To tell slow warming from a dead download, SSH to the pod and check live state, not the pulled `log_tail.txt` (it lags). Read the tmux byte counter twice about 30 s apart. Run `ss -tn | grep -c ESTAB`: 0 established connections while "downloading" means the download is dead. GPU idle fits both cases, so it doesn't tell them apart. For a confirmed dead download with no checkpoints, run `down --force` and then `up` fresh. After a second death at the same offset, stop and investigate locally before spending on a third pod.
- **why**: The download died at 54% with the process alive and the pod billing $4.39/hr. The pulled log was frozen even earlier. The wrapper writes the exit sentinel and self-stops when `run.py` exits, so restarting in place trips the cost dead-man switch.
- **confidence**: single-run
- **refs**: M124

### MO-13
- **rule**: In watch poll loops, branch on the `exit_code` field in `cli.py watch --once --json` output. Never append `|| true` to the command whose exit code you branch on. To tolerate transient SSH failures, alert only after 3 or more consecutive unparseable results.
- **why**: `out=$(cmd) || true; code=$?` always gives 0. Exit 3 ("running, nothing new") was read as exit 0 ("COMPLETED") on the first poll, and a real crash (20) would have been misread the same way.
- **confidence**: single-run
- **refs**: M132

### MO-14
- **rule**: When the watcher reports TIMED_OUT with "pod is EXITED with no mirrored sentinel", the log shows clean progress and then an abrupt stop (no traceback, OOM or disk error), and cost is below the max-hours cap, check the RunPod balance first, not the trainer. An EXITED pod is not billing GPU. `terminate_pod` works even at zero balance; use it to stop volume billing. Resume from the pulled checkpoint and optimizer (V2-10).
- **why**: A run exited at about step 2500 of 3000 at about $8 / 2.4 h. `rescue` failed with "Your account balance is too low to rent a pod". A genuine hang looks different: it sits on the same step and burns toward the max-hours timer. Separately, one pod EXITED with no sentinel right after its final save with the balance intact (cause unknown), and `rescue` recovered everything.
- **confidence**: single-run
- **refs**: M123, M095

### MO-15
- **rule**: If an EMA-on run's samples turn to noise while the loss stays normal, check `toolkit/ema.py` (`grep -n gap`). The shadow update must be `s_param_float.sub_(gap * one_minus_decay)`, not `add_`. Before enabling `use_ema: true` on any code merged from upstream after 2026-09-09, confirm the fix is present. A re-merge can silently revert a local patch.
- **why**: Upstream commit `4a41f14` (2026-09-09) flipped the EMA sign, so the shadow diverges at about (1.01)^n with decay 0.99. Step-250 samples were fine and step-500 samples were pure noise, with loss at 0.1–0.24. The effective LoRA delta ‖B·A‖ grew 170× between 250 and 500 (max 2.5 → 412). Sampling and saving both use the shadow, so every checkpoint was garbage. Diagnostic: per-layer ‖B·A‖ growing more than 10× per 250 steps with normal loss means EMA divergence.
- **confidence**: single-run (verified on-pod: 500 updates toward 1.0 gave −143.8 broken vs 0.993 fixed)
- **refs**: M133


## 6-review

### RV-01
- **rule**: The final-step weights are the no-suffix `<run>.safetensors`; there is no `_0000NNNNN` file for the last step. Enumerate both stepped files and the no-suffix file when reviewing, and treat the no-suffix file as step == total_steps.
- **why**: A 2500-step run with `save_every: 250` produced stepped saves 250-2250 plus the no-suffix file holding step 2500. Remote pull tooling that parses only stepped names reported no new checkpoint on the final pull even though the file was pulled. Real remote output path is `/workspace/runs/<run>/output/<run>/`.
- **confidence**: validated
- **refs**: M134, M135

### RV-02
- **rule**: Do not assume the final checkpoint is bad or good; review the trajectory. Memorization and drift often rise with steps, so earlier checkpoints frequently generalize better, but in some runs the final save is the best.
- **why**: Several runs peaked mid-run: winner step 1000 of 3000 (step 2000 had 4 memorized images and worse novel generalization); v2 peaked 1250-1500 with text leak worsening after ~1750 and the final 3000 regressing to a flat base-like outlier; v3 peaked at 1000 of 2500. CONFLICT: a muted film-photo style was strongest at its final save (2500) with no over-bake or memorization, so "don't pick the last save" did not apply there.
- **confidence**: validated
- **refs**: M002, M030

### RV-03
- **rule**: For Krea2 (trained on Raw), judge text leak and OOD coverage on Krea-2-Turbo renders, never on Raw training samples.
- **why**: Omitted sigils rendered as gibberish logotypes on Raw samples; on Turbo @1.0 the same 12 checkpoints rendered actual geometry (cued from ~1500, stochastic on uncued prompts by ~2500, dominating by 3000). Daylight prompts took dusk on Turbo but stayed daylight on Raw. Second confirmed case of Raw samples over-reporting both failures.
- **confidence**: validated
- **refs**: M031

### RV-04
- **rule**: To pull an under-bound transformation style (form weirdness) onto novel subjects, stack the design vocabulary in the prompt; raising LoRA scale does not surface what the framing doesn't. Bake that vocabulary into the assisted prompt so a plain subject auto-wraps.
- **why**: Fixed seed, step 1000: plain "a fox, <anchor>, <trigger>" gave a realistic animal; adding "creature with horns and fangs" was partial; full design vocab produced the intended ornate creature. Raising scale 1.4→1.8 on plain prompts changed nothing. Confident real nouns invoke the base prior; generic framing ("a creature") surfaces the style.
- **confidence**: single-run
- **refs**: M002

### RV-05
- **rule**: For the final checkpoint pick, score individual full-res images, not montage grids. Montages are fine for full-coverage trajectory scans.
- **why**: Per-image full-res Gemini-Pro scoring gave the winner 6.17/10 vs 5/10 from the montage grid; the 3-way per-image comparison (1000 vs 1250 vs 1500) also found 1250 was a trough (4.00) and 1500 a specialist for objects/architecture. Separately, small montages (per-prompt trajectory grids ~6x2 at ~110px cells; per-step 5x3 grids) read serially covered 12 checkpoints x 15 prompts in ~10-12 reads. NOTE tension: montages for coverage, full-res for the verdict.
- **confidence**: single-run
- **refs**: M002, M136

### RV-06
- **rule**: Verify any subagent/proxy claim of "over-cook" by directly inspecting the exact frames before acting on it.
- **why**: A subagent reported over-cook after ~3500 steps; direct inspection of step 1000 vs 6000 frames showed clean, stable outputs. The real late degradation was only on an unseen full-body input. Third time a proxy narrative failed direct verification.
- **confidence**: validated (repeated)
- **refs**: M005

### RV-07
- **rule**: Never discard a bake-off arm without the full quality pass over both arms; a spot-check is not a verdict.
- **why**: A bake-off arm was stopped on a spot-check verdict, compounding the reserved-decision error.
- **confidence**: single-run
- **refs**: M137

### RV-08
- **rule**: Edit-LoRA generalization is framing-dependent: tight frontal faces work, action/full-body/small-face inputs collapse (float-off-face, whole-head replacement). Scope the shipped claim to the framings that pass.
- **why**: Flux.2-dev edit had a usable window only ~750-1000 for tight frontal faces and over-cooked after; Qwen-2509 step 2500 was good on close frontal input but failed on full-body/synthetic inputs.
- **confidence**: validated
- **refs**: M005

### RV-09
- **rule**: Generic image metrics can invert on some styles. On a soft-focus style, a Laplacian detail metric ranked checkpoints in opposite orders at different scales; use a measure that tracks the artist's eye (here, hue-family count).
- **why**: Strongly applied soft-focus LoRA lowers high-frequency energy, so "closer to dataset detail value" was not "better".
- **confidence**: single-run
- **refs**: M048

### RV-10
- **rule**: If the trigger is inert (the no-trigger control picks up the style at every checkpoint), the style has bound globally; plan a regularization dataset for v2 rather than more caption dropout.
- **why**: Trigger never became a switch across every checkpoint of two video LoRA runs.
- **confidence**: single-run (fix not yet tested)
- **refs**: M138

### RV-11
- **rule**: Don't use extra training steps or a base swap to fix mushy pixel art. Grid crispness is a base/VAE property and stays roughly constant across steps (style intensity grows, crispness doesn't).
- **why**: Klein 9B and Krea2 were mushy the same way at every step on the same pixel-art dataset.
- **confidence**: validated (two bases)
- **refs**: M010

### RV-12
- **rule**: For trigger-alone variety LoRAs, pick from the early-mid band, not the final save, and test the same prompt × ~5 seeds at each checkpoint: 5 distinct variants = inside the window; 4/5 dominant = past the peak. Don't train longer to fix weak variety.
- **why**: Variety peaked at step 2000 of 3500 (5/5 distinct materials), then narrowed (2250: 2/5 dominant; 2500: 4/5) and fully collapsed by 3000–3250; fidelity dropped 3.0→2.0 by 3500. Normal style LoRAs improve late; variety LoRAs invert that.
- **confidence**: single-run
- **refs**: M009

### RV-13
- **rule**: When fusing several style registers under one trigger, expect fusion only in a narrow early window and ship an early checkpoint. The register closest to the base prior (and any anchor word that primes it) commits fastest and erodes the others with more steps.
- **why**: A 3-register fusion run (Klein 9B, rank 64, lr 2e-4, EMA off, 5000 steps) fused all three only around step 1500; the halftone register was non-monotonic afterward and the run drifted painterly. The eye-only pick (2250) was halftone-weak (0/9) under a full Gemini pass.
- **confidence**: validated (repeated across v5 and v6 runs)
- **refs**: M056

### RV-14
- **rule**: Judge fine-scale texture registers (halftone, grids, crosshatch, grain, craquelure) on native-resolution crops, never on downscaled montages. Use full-frame coverage tiles, 2× zoom of each tile, and a pointed question ("is X present, and where"). For the final presence/absence verdict use blind, unlabeled crops with neutral filenames. Use montages only for gross composition/palette/collapse checks.
- **why**: Montages (360–980 px tiles) reported "no halftone" on the checkpoints where native crops showed crisp grid/dot overlays. A native 480 px crop still missed craquelure four times until full coverage + 2× + pointed question. Baking the question into a label made the vision proxy parrot "present!" on an image a blind rerun proved smooth. Also missed text overlays at montage scale.
- **confidence**: validated (repeated on several projects)
- **refs**: M139, M140, M056

### RV-15
- **rule**: Before picking from a synthetic candidate set whose style includes grain/noise/texture, put 1:1 crops of the reference next to 3–4 candidates. Numeric blockiness checks can't separate grain from JPEG blockiness.
- **why**: 64 synthetic candidates were approved from 300 px contact sheets as "coarse grain"; 1:1 crops showed the reference had pixel-level salt-and-pepper grain while candidates had smooth tones with a faint regular mesh. The reference itself was JPEG-blocky (8×8 edge ratio 1.42 vs ~1.03).
- **confidence**: single-run
- **refs**: M139

### RV-16
- **rule**: When the artist says they see a register the review reported absent, believe the artist and re-check the review method. Artist eyes on the raw file beat the proxy pipeline.
- **why**: An artist spotted craquelure in a raw sample after the review reported "no craquelure" four times.
- **confidence**: single-run
- **refs**: M139

### RV-17
- **rule**: Gate the final checkpoint pick on an independent Gemini Pro vision pass that gets the real dataset as ground truth plus the candidates, with a strict skeptical rubric (style match vs reference, subject legibility, bleed on controls, defects, blunt verdict). Use grid/montage scoring only for the coarse trajectory; score individual full-res images (ideally 3-way same-prompt across top candidates) for the final pick.
- **why**: A single-image describer confirmed structure (legibility, no bleed) but missed weak aesthetic fidelity (style-match 4/10), mode collapse, a gibberish-text artifact and warped anatomy, and preferred a different checkpoint. Grid scoring undersold the winner (5/10) vs per-image full-res (6.17/10) and hid per-mode splits.
- **confidence**: validated (two runs)
- **refs**: M141

### RV-18
- **rule**: Use the quality-tier vision model (e.g. gemini-3.1-pro-preview), not the fast tier, for checkpoint verdicts on subtle texture.
- **why**: A fast (flash-lite) wide pass said "v6 ≈ v5, no improvement"; the pro pass over every image flipped it (halftone present 4–5/9 vs 1–2/9). The fast tier under-reads subtle texture.
- **confidence**: single-run
- **refs**: M056

### RV-19
- **rule**: For vision-LLM checkpoint comparisons, don't use absolute ordinal rubrics. Build per-prompt tiles with both checkpoints on the same prompt, force a winner + margin + reason, and alternate positions to cancel bias. True/false artifact flags from absolute passes are still usable.
- **why**: An absolute 0/1/2 rubric over 100 outputs returned exactly 1.00 mean on every dimension for both checkpoints; pairwise immediately split 14–11 with 6–0 clear margins.
- **confidence**: validated (two projects)
- **refs**: M142

### RV-20
- **rule**: When judging a LoRA against heavy reference plates (especially restyles), track the register pairwise against step 0 at the same prompt+seed. Rising source preservation plus texture gain is the ideal restyle, not a weakening edit.
- **why**: An absolute register judge scored a step-750 restyle 0 while pairwise vs base called it a large win (5/5 beat base pairwise; 4/5 read 0 absolutely). ai-toolkit samples share a seed per prompt slot across checkpoints, so step 0 is a clean control.
- **confidence**: single-run
- **refs**: M142

### RV-21
- **rule**: Use pairwise "closer to reference style?" judging to answer whether the style binds; stop trusting it once a checkpoint wins ~8/9. Past that, measure metrics with headroom against the dataset value: mean and max Laplacian variance (frames scaled to a fixed size), hue diversity per output, structure reproduction.
- **why**: Pairwise judge went 4/9 → 8/9 after a fix, then step 500 vs 1000 was a 4/4/1 wash while the detail metric rose 45%→54% of dataset value. The max metric (38 vs dataset 108) localized the gap to undescribed structure.
- **confidence**: single-run
- **refs**: M077

### RV-22
- **rule**: When a candidate differs from others by prompt vocabulary, write the register-judge description with no words shared with that prompt, add the generic look to `--exclude`, or decide from 1:1 crops against the reference plates. A perfectly lopsided, order-consistent sweep is a warning sign. Same-prompt comparisons (scale A vs B) are not affected.
- **why**: A render prompted with words overlapping the `--register` text won 20/20 with perfect order consistency and the judge recited the words back; at 1:1 it showed the base's generic horizontal tears, not the reference's vertical curtains. Honest comparisons on the same rig were 6–4 and 7–3 with 3/15 order-inconsistent. Tool: `scripts/register_judge_gemini.py`.
- **confidence**: single-run
- **refs**: M143

### RV-23
- **rule**: When a vision describer calls a late checkpoint the "densest composite" or "every signature element present", treat it as a collapse warning. Pick the winner as max style activation while the prompt subject stays readable, different prompts give different compositions, and controls stay clean. Treat "subject identity lost / overfit indicator" as a hard disqualifier. Gap-fill (e.g. every 200 steps) around the candidate band before committing.
- **why**: A checkpoint picked for "peak signature-kit fidelity" (2400) turned every subject into the same chrome blob; 1800 kept a recognizable horse with the style vocabulary. The collapse cliff on the Klein stubborn-style recipe is sharp (~200 steps).
- **confidence**: single-run
- **refs**: M144

### RV-24
- **rule**: On Klein 9B high-LR style runs (lr 2e-4, rank 64, EMA off, small datasets), expect late degradation in order: control-prompt bleed → peak style → gibberish text/watermarks → prompted-color drift → subject-vocabulary drift. Pick before bleed if trigger control matters; pick the last checkpoint before text/color/subject indicators for max style; avoid the final save.
- **why**: On a 24-image / 3000-step run: bleed ~1500, peak ~2500, text ~2750, color and subject drift ~3000. Step numbers scale with dataset size and LR; the ordering is the reusable part.
- **confidence**: single-run
- **refs**: M145

### RV-25
- **rule**: On text-strong bases (Krea2, Qwen lineage), early-checkpoint text leaks of a word-like leetspeak trigger are an undertraining signal. Re-check at the fidelity-peak checkpoint before discarding the base or trigger.
- **why**: Krea2 rendered a word-like leetspeak trigger as literal text (6 hits/batch at steps 250 and 500) but leaks decayed to 0 by step 2000, where Krea2 became arguably the best model. Klein 9B bound the same trigger as an invisible style token. Judging from the two earliest checkpoints killed the eventual winner.
- **confidence**: validated (confirmed on the full run)
- **refs**: M146

### RV-26
- **rule**: For Ideogram v4 style LoRAs, pick a text-clean checkpoint by capability-sampling several late checkpoints on the real endpoint at native resolution; re-verify on any checkpoint change. Never infer a scale law from a single seed.
- **why**: Step 2250 rendered prominent gibberish overlays; 2750 had zero text across 8 images. An apparent "low scale leaks, high scale clean" pattern was one seed; 75 cells (5 seeds × 3 scales × 5 prompts) showed essentially zero spurious text at any scale.
- **conflict**: DP-23 (M053) says lowering strength 1.0→0.80–0.85 cuts hallucinated text substantially on text-heavy-dataset LoRAs. Here text leak did not track scale on Ideogram v4. Different bases and causes; keep both.
- **confidence**: validated (75-cell characterization)
- **refs**: M140

### RV-27
- **rule**: For Qwen-Image-Edit paired LoRAs, rank checkpoints on both the targeted edit and global background change (e.g. sharpness vs source outside the subject box). Don't stop at the targeting peak if the whole frame must change.
- **why**: The named subject was edited correctly from ~step 250 (1750 won a 7-image targeting ranking) but the background stayed close to the source until ~2500–3000 (background Laplacian vs source 3.2× at 1750 → 0.76× at 2500). Klein 9B edit is the opposite: it re-renders the whole frame but invents/misplaces the subject in ~10% of renders and bled into the no-trigger negative by 2500.
- **confidence**: single-run
- **refs**: M080

### RV-28
- **rule**: Expect thin dataset tiers (few images of a sub-type) to peak later than the main style.
- **why**: A style bound by step 250 with its craquelure register emerging ~1000; a thin 8-image tier peaked late (~2500); zero memorization at all 12 checkpoints.
- **confidence**: single-run
- **refs**: M147

### RV-29
- **rule**: Use subagents/describers for trajectory shape (when style emerges, when bleed starts), and pick the winner from direct inspection of 6–12 images at candidate steps. When the user says outputs look bad, treat that as data and reread notes for "barely reads as", "overfit indicator".
- **why**: The describer-named winner was the collapsed checkpoint; the user's "looks terrible, collapsed" was correct.
- **confidence**: single-run
- **refs**: M148

### RV-30
- **rule**: For descriptor-suffix or mode-anchor style LoRAs, the checkpoint where the descriptor-only (no trigger) sample fires the FULL style, including palette, has "graduated". Prefer it over an earlier one that only looks complete when triggered.
- **why**: Triggered prompts looked strong at 2500 but descriptor-only missed the palette; at 3500 it fired palette + texture + flares + DOF. On a multi-mode LoRA, 1500 was the only checkpoint where every mode routed when triggered AND fired un-triggered. CONFLICT (different controls): other lessons (CP-24, RV-36) treat style appearing on a BARE subject prompt with no trigger and no descriptor as the over-bake cliff. Descriptor-only firing is good; bare-subject firing is bleed.
- **confidence**: validated (two runs)
- **refs**: M061

### RV-31
- **rule**: Before any checkpoint verdict or version comparison, run the quality-mode Gemini pass (`gemini-3.1-pro-preview`, `--mode quality` in `scripts/review_samples_gemini.py`) over EVERY sample; re-score both versions in quality mode for cross-version comparisons. Fast (flash-lite) mode only locates a candidate band. Still eyeball finalists at full resolution on top.
- **why**: A fast pass plus ~20/156 spot-checked montages produced a wrong "no improvement" verdict on a subtle halftone texture. The quality pass takes ~40–70 min for 150–260 images.
- **confidence**: single-run
- **refs**: M149

### RV-32
- **rule**: Don't trust high VLM fidelity scores alone; check finalists for mode collapse (every subject rendered as the same composition).
- **why**: Gemini scored palette/fidelity 3.0 at step 500, but every subject had collapsed to the identical "centered vertical light beam".
- **confidence**: single-run
- **refs**: M063

### RV-33
- **rule**: Review texture-level styles at native resolution with 1:1 crops; downscaled montage tiles under-read style.
- **why**: A sun panel looked weak at 360 px tiles but was fully present at native 640 px. 1:1 crops showed strong register (oil-smear, streak curtains) that thumbnails hid.
- **confidence**: single-run (two projects)
- **refs**: M063, M085

### RV-34
- **rule**: Inspect the full checkpoint grid across the key prompts before picking; don't extrapolate from 2 of N samples or call a stop on an early dip. Checkpoint quality is non-monotonic, and some bases bloom late.
- **why**: Krea2 peaked at 2500 after being judged "failing" at 250/500 and stopped; a resume found the peak. A Klein EMA-off restyle run oscillated every ~500–1000 steps: different collapses at 1000–2500 and 3000–3500, then rebounds at 2750 and 3750. Picks made from 2 of 16 samples were overturned twice by full-grid inspection.
- **confidence**: validated (several runs)
- **refs**: M150, M085, M082

### RV-35
- **rule**: `walk_seed` sets seed = `sample.seed` + prompt index, so each prompt uses the same seed at every checkpoint. Use training samples for trajectory and fixed-step prompt-vs-prompt comparisons only; measure seed diversity by rendering one checkpoint at 8–12 seeds on the endpoint.
- **why**: Read from `jobs/process/BaseSDTrainProcess.py`. A cross-checkpoint "is it probabilistic" test nearly reported a false failure. A clean blank-frame training sample was seed luck: the same frame on fal gave streaks.
- **confidence**: validated (verified in source)
- **refs**: M151, M017

### RV-36
- **rule**: Pick the last checkpoint where the bare (no-trigger) control is still clean, with the next earlier checkpoint as a safety margin if users will push strength or stack LoRAs.
- **why**: Treatment peaked at 1400, the last clean-bare-control step; bleed began at 1600 and was severe by 2000. 1000 was the runner-up with ~400 steps more margin.
- **confidence**: single-run
- **refs**: M082

### RV-37
- **rule**: For edit LoRAs, Qwen-Image-Edit-2511 targets a named figure earlier and with less bleed than Klein 9B edit; Klein converges and bleeds into the no-trigger negative sooner, so check its mid-run checkpoints.
- **why**: In one A/B on the same pairs, Qwen targeted the named figure from step 250 with no bleed at any step; Klein's best was ~500–1250 and it bled by 2500. Qwen won on fal (correct in-place edit on 7/7 inputs); Klein had better print texture but 3/28 failures.
- **confidence**: single-run
- **refs**: M017

### RV-38
- **rule**: In contact sheets and comparisons, label missing renders MISSING; never silently substitute another cell.
- **why**: Stated as a rule after a fal download failure left gaps in a sheet.
- **confidence**: single-run
- **refs**: M017

### RV-39
- **rule**: Check a VLM judge's high score against vocabulary overlap: if the register text shares words with the prompt, the judge may be matching words, not pixels.
- **why**: A judge gave 20/20 to a glitch phrase that only added the base's generic RGB fringing and scanline tears.
- **confidence**: single-run
- **refs**: M042

### RV-40
- **rule**: Never auto-pick the last checkpoint. Review at least 3 late saves (about 50%, 75% and the last), scoring style commitment, content fidelity, text legibility and generalization. When retraining with the same config, review the full trajectory again instead of assuming the previous peak step. If commitment swings wildly with no clear peak, rank is probably too high for the dataset size.
- **why**: 24 images at rank 96 on Klein 9B: strong at 1000, weak at 1500 and 2000, strong at 2250, and text garbling at 2500. The peak was 2250, not the final save. In another case, an identical-config retrain moved the peak from 1000 to 1500.
- **confidence**: validated (two runs show it)
- **refs**: M152

### RV-41
- **rule**: For anchored-trigger style LoRAs, score controllability by bare-prompt bleed (no anchor, no trigger), not anchor-only bleed. Anchor-only bleed is by design, and the anchor phrase becomes the practical off-switch. The last checkpoint with clean bare prompts is the last one that stacks well with other LoRAs. Tell the user the trade-off: about 2800 steps for stackability, 3600 for an always-on style.
- **why**: Anchor-only fired the style at step 400. Bare "a horse" bled from 1200, stayed mostly clean to 2800, and broke catastrophically by 3600 at rank 64. In another run, anchor-only samples reproduced most of the look at every step, so the anchor carried much of the signal.
- **confidence**: validated (seen on two projects)
- **refs**: M153, M043

### RV-42
- **rule**: Before shipping, run two capability sweeps on the candidate checkpoints: bare-trigger prompts and rich descriptive prompts. Rank checkpoints by how well variety holds across both. Under rich prompts, ignore subject legibility (it flattens toward 10/10). Discount dataset-feature hits when the prompt itself names those features.
- **why**: The bare-prompt winner had 6/10 pure variants bare but 1/10 rich. The checkpoint that held up (5/10 bare, 4/10 rich) became the pick. Rich prompts naming dataset features gave a 10/10 overlay hit rate at step 250, vs 3/10 bare. A full extra sweep cost under $5.
- **confidence**: single-run
- **refs**: M154

### RV-43
- **rule**: For style LoRAs used for both t2i and ctrl_img edit/restyle, give edit-mode samples heavy weight and expect the edit window to close first. Pick mid-run, not the final save. If edit is the priority for v2, train fewer steps (≤2000) or at lower rank.
- **why**: Run 1 (rank 64, lr 1e-4, 3500 steps): edit was usable only at 1000–1750, and past about 2000 the LoRA ignored the control image. t2i text was legible at 1250–1750. The final save was the worst for both. Run 2: restyle progressively ate the input, so 750 kept the photo and by 1500 it was fully replaced. Sweet spot 750–1000.
- **confidence**: validated (two projects)
- **refs**: M155, M069

### RV-44
- **rule**: Measure bleed with a control prompt whose wording shares nothing with the caption template (e.g. "a photograph of a dog"). Composition phrases repeated in every caption ("white background", "the word X") become back-door triggers, not just nouns.
- **why**: The no-trigger control bled because it reused caption template phrases.
- **confidence**: single-run
- **refs**: M155

### RV-45
- **rule**: At lr 2e-4, expect an early winner. Save and review from step 250.
- **why**: Klein 9B, rank 32, lr 2e-4, anchored captions: the full style bound at 500 (runner-up 250), bled past about 1000, and from 750 on the out-of-distribution third view mode-collapsed.
- **confidence**: single-run
- **refs**: M156

### RV-46
- **rule**: For Krea2, don't discard a late checkpoint because of leaks in its Raw training samples until it has been tested on Turbo.
- **why**: Raw samples at step 2750 showed an unprompted giant-orb leak and a subject drop. A 52-image Turbo test at scale 1.0 reproduced neither, and 2750 became the winner.
- **confidence**: single-run
- **refs**: M095

### RV-47
- **rule**: For edit LoRAs that must keep blank frames blank, review the blank-input columns at every checkpoint. Validate the blank test through training, not only on the base probe.
- **why**: A blank-frame run held near-white fades at 750–1000, regressed at 1250–1500 (blank black became a gibberish text page), and held again at 2000. A cue that was neutral on the base never learned to keep white empty.
- **confidence**: single-run
- **refs**: M025

### RV-48
- **rule**: Don't trust a wide Gemini pass alone on structural or palette styles. It over-flags "palette bleed" on controls that are naturally warm and under-scores repetition. Confirm with direct reads and deploy-endpoint outputs.
- **why**: Observed on a mirror-shard style review.
- **confidence**: single-run
- **refs**: M097

### RV-49
- **rule**: Expect prompts with held objects (e.g. a person holding a poster) to pull in dataset subjects at later checkpoints. Include one in the review set.
- **why**: A held-poster prompt leaked dataset hands and a woman at every step from 1500 on.
- **confidence**: single-run
- **refs**: M097

### RV-50
- **rule**: Never rank FLUX.3 Klein checkpoints from training samples at strength 1.0, or from JPEG samples. Render the candidates on the fal base endpoint as PNG at 1.2-1.6 and judge those beside the references.
- **why**: On one run the judge scored training samples 0.2-0.7 against 1.45 for the dataset, and a v2 was nearly called for nothing; the same checkpoints scored 0.9 on fal at 1.0 and 1.7 at 1.6. On another run grain looked absent in JPEG samples but measured within the reference range on fal PNGs. Halation showed on fal at 1.0 but not in the training samples.
- **confidence**: validated
- **refs**:

### RV-51
- **rule**: On FLUX.3 Klein style runs, treat an absolute judge score as a flag, not the pick. Pick by eye on fal renders beside the references. Before trusting a judge's rubric, check it lists the qualities that must stay crisp as well as those that should be soft.
- **why**: The per-sample review gave every checkpoint the same score on one run and stayed flat from step 500 on another. The register judge saturated on two datasets. On a third it scored the final save at dataset level because its rubric rewarded overall softness, and the user rejected that checkpoint as too soft compared with the references.
- **confidence**: validated
- **refs**:


## 6b-deploy

### DP-01
- **rule**: Sweep LoRA strength on the deploy endpoint before comparing checkpoints there.
- **why**: ~$7 of fal comparisons ran at an unswept scale 1.0 on a video LoRA whose style only appears at ~2.4-2.75; the checkpoint ranking dissolved once strength and prompt dialect were fixed. Winner deployed at scale 2.75.
- **confidence**: single-run
- **refs**: M048

### DP-02
- **rule**: When reporting fal inference parameters, read them from `scripts/fal/inference.py` `DEFAULT_*` constants or the run's `manifest.json`, never from generic model knowledge. Klein 9B (`fal-ai/flux-2/klein/9b/base/lora`) defaults there: lora_scale 1.4 (calibrated by sweep, not the endpoint default), guidance_scale 5.0, num_inference_steps 28, image_size `landscape_4_3` (~1024x768), acceleration none, empty negative prompt.
- **why**: Defaults were misreported twice from prior knowledge (guidance ~3.5, square size).
- **confidence**: validated
- **refs**: M157

### DP-03
- **rule**: For Flux.2-dev (arch `flux2`) LoRAs, run the fal sweep with `scripts/fal/inference.py --base flux2-dev` (`fal-ai/flux-2/lora`, guidance default 2.5). Its scale is uncalibrated; 1.4 is only a sweep starting point.
- **why**: Both bases share the `loras: [{path, scale}]` schema; only Klein's 1.4 was calibrated.
- **confidence**: single-run
- **refs**: M158

### DP-04
- **rule**: For character LoRAs with an embedded-by-omission trait, sweep for the trait's firing per prompt register, not just likeness. Include a rich-environment prompt and a strong-clothing-prior style prompt; pick the lowest scale where the trait fires in deployment registers and document registers where the base prior still wins.
- **why**: Klein 9B step-750 sweep 0.9→2.0 x 3 prompts x 2 seeds: likeness at ~1.0 everywhere; the trait fired at 1.0 on training-format prompts, ~1.7 in rich environments, and not at all at 1.7 in a period oil-painting register. No degradation through 2.0; deployed at 1.7. CONFLICT/NOTE: this exceeds the older Klein style-LoRA sweet spot of 1.0-1.5, which does not bound character LoRAs with embedded traits.
- **confidence**: single-run
- **refs**: M159

### DP-05
- **rule**: On Krea-2-Turbo, sweep scale using prompts whose descriptors fight the LoRA's modal look (age, palette), not just canonical prompts. Working band ~1.0-1.4 at ≤1K; it tightens toward ~1.0 at 2K; below 0.8 reads flat/murky on dark scenes.
- **why**: Sweep 0.6-2.0 x 3 prompts x 2 seeds: no structural collapse at any scale (unlike Flux.2-dev text leak at 1.25, shape collapse 1.5-2.0). From ~1.6 the modal look overrides descriptors ("elderly woman" renders young), palettes drift pastel. At 2K, scale 1.2 already showed cool palette drift. Core-style prompts looked fine at every scale.
- **confidence**: single-run
- **refs**: M160

### DP-06
- **rule**: Before declaring a fine-texture register missing at deploy, test at the endpoint's real max resolution with explicit width/height, not fal's sub-1K presets. Scale never unlocks a missing register.
- **why**: A craquelure register was absent at 0.6-2.0 at 768x1024 but fired cleanly at 1536x2048 @ 1.0. Krea-2-Turbo is distilled for 1K-2K (Raw is 1K-only).
- **confidence**: single-run
- **refs**: M160

### DP-07
- **rule**: Train Krea2 style LoRAs on Raw and deploy on `fal-ai/krea-2/turbo/lora`; bolder far-from-prior styles need a gentler Turbo scale. rank 32 / lr 1.5e-4 peaking around step 2500 has worked twice.
- **why**: A far-from-prior style won at step 2500 @ Turbo 1.0 (clean band 0.8-1.0, over-drive ≥1.2), with no overcook or baseline bleed through 3500 and a plateau 1500-3500. Another Krea2 style at the same settings landed in a 1.0-1.25 band. Cost $11.66 GPU + ~$5 fal. NOTE: DP-05's general 1.0-1.4 working band is wider than this style's 0.8-1.0 band — band depends on how bold the style is.
- **confidence**: validated (second Krea2 win at these settings)
- **refs**: M161

### DP-08
- **rule**: Krea-2-Turbo collapses same-prompt seed diversity (a base property). For identity-diverse use, run a scale-0 base control before blaming the LoRA, and drive identity through per-image prompt descriptors (complexion, age, hair, face shape) baked into assisted-prompt guidance; use the non-distilled base if seed-level diversity is required. Do not retrain for this.
- **why**: A 4-seed same-prompt test returned near-identical subjects at every checkpoint and at scale 0; four prompts with distinct identity descriptors gave four distinct people in-style. Raw training samples showed normal seed diversity.
- **confidence**: single-run
- **refs**: M162

### DP-09
- **rule**: Klein training samples are not the verdict for edit/restyle: render candidate checkpoints on `fal-ai/flux-2/klein/9b/base/edit/lora` across a scale sweep. On that endpoint use base Klein with no LoRA as the negative control, not a no-trigger prompt. With EMA off, test every candidate checkpoint; neighbours oscillate.
- **why**: Training sampled at guidance 4 / 20 steps; the endpoint runs ~5 / 28 steps, and restyle at 1.2 was much subtler than training ctrl_img samples at the same checkpoint. Trigger and no-trigger edits were nearly identical at every checkpoint. Step 1000 collapsed every restyle into flat line art and 1250 swung back.
- **confidence**: single-run
- **refs**: M033

### DP-10
- **rule**: Judge a caption degree dial on the deploy endpoint at fixed seed with 1:1 crops, never from training samples alone.
- **why**: Training samples at 1.0 showed a strong clean melt dial; on fal at 1.4 it was weaker and flare-laden, with guidance/steps ruled out.
- **confidence**: single-run
- **refs**: M074

### DP-11
- **rule**: When one checkpoint holds a register you can't re-derive and another holds behavior you can't merge into it, stack both on one fal request (`loras: [{path, scale}]` accepts up to 3 on krea-2/turbo and the flux-2 family) before paying for another run. Sweep A 1.0-1.6 x B 0.4-1.0 (~30 renders, ~1 hour) with `scripts/fal/stack_test.py` (`scripts/fal/inference.py` does not stack). Always run the single-LoRA-at-equivalent-scale control, and check over-drive and the weaker LoRA's fragile branches.
- **why**: v3 @1.3 + v5 @0.6 gave texture 2, interiors 6/6, day/night luminance gap +59, vs v3 @1.9 alone texture 2, interiors 3/6, gap +30. The texture gain was mostly magnitude; the real gain was on the other axes.
- **confidence**: single-run
- **refs**: M163

### DP-12
- **rule**: When an unwanted element appears that the trained cue phrase names, swap the prompt to another trained cue before touching weights or merging. Keep combined scale of stacked Qwen-Image-Edit LoRAs around 1.0-1.25.
- **why**: Stacking two Qwen-Edit-2511 LoRAs: with a cue containing "rain" the streaks survived every mix even at 0.5; with another trained cue no mix produced streaks, including the first LoRA at 1.0 alone. 1.0+1.0 over-drove into dark mush with destroyed faces; 1.0+0.25 still broke a face; sweet spot 0.75 + 0.25-0.5.
- **confidence**: single-run
- **refs**: M164

### DP-13
- **rule**: For edit LoRAs that must leave regions untouched, add inference-time region compositing (segment the effect, alpha-blend over the original input). Lowering strength (0.7-0.8) or using an earlier checkpoint only reduces plasticizing and weakens the effect.
- **why**: Any full-image edit (Klein, Flux.2-dev, Qwen-Edit) re-encodes through the VAE and re-renders the whole frame; on Klein 9B this stripped pores and clumped beard hair even with clean pairs.
- **confidence**: validated
- **refs**: M032, M005

### DP-14
- **rule**: When shipping a vocabulary-as-style LoRA, document the back-door words (omitted recurring nouns) for users.
- **why**: Prompting any omitted noun activates the LoRA without the trigger (see CP-02).
- **confidence**: single-run
- **refs**: M071

### DP-15
- **rule**: Run a cheap cross-domain probe (~10 photography-prompt images, ~$0.15 on fal Klein 9B) before committing a style checkpoint. Classify outputs photo / 3d_render / hybrid: >~70% hybrid means graceful hybridizing; 100% render-preserved means the LoRA dominates prompt vocabulary.
- **why**: In-domain variety counts did not predict cross-domain behavior (see BR-11).
- **confidence**: single-run
- **refs**: M035

### DP-16
- **rule**: Before recommending a fal scale for a LoRA family, sweep it: 3 prompts (training-format match, novel subject in training format, long scene + dataset vocabulary word) × 2 seeds (same seeds across scales), first a broad pass (0.5/1.0/1.5/2.0/2.5) then 0.1 steps across the useful band. Score LoRA signal vs base prior, signature-element density, and composition crowding. Re-sweep for every base/endpoint.
- **why**: 9 strengths × 3 prompts × 2 seeds = 54 images, ~$0.90, on `fal-ai/flux-2/klein/9b/base/lora`. A 0.25-step sweep missed a 1.2→1.3 plateau transition visible at 0.1 steps. Useful band 1.0–1.6; quality cliff 2.0–2.5.
- **conflict**: The file recommends a default of 1.25 for Klein 9B base in its description and "how to apply", but its calibration table marks 1.4 as the recommended default. M056 also references Klein's 1.4 default and found a rank-96 LoRA best at ~1.25.
- **confidence**: single-run (methodology repeated elsewhere)
- **refs**: M165

### DP-17
- **rule**: Higher-rank LoRAs need less fal scale; expect a rank-96 Klein LoRA to deploy below the usual Klein default (~1.25, usable 1.0–1.4).
- **why**: At 1.5+ subjects washed out on a rank-96 Klein LoRA; a 48-image sweep (6 scales × 4 prompts × 2 seeds) set ~1.25.
- **confidence**: single-run
- **refs**: M056

### DP-18
- **rule**: When stacking several style triggers (or several registers) in one prompt, lower the scale (e.g. 1.25 → ~1.0).
- **why**: Three style triggers + subject at 1.25 was muddy on every checkpoint (best ~3/10 clean across a 120-render sweep); at ~1.0 (0.85 also clean) the combination fused cleanly. Over-conditioning, not a bad checkpoint.
- **confidence**: validated (120-render sweep + confirming render)
- **refs**: M056

### DP-19
- **rule**: Distinct opaque triggers per register (one per mode) give register-on-command with zero bleed on bare prompts; opaque triggers don't fire uninvoked.
- **why**: Per-register triggers produced strong halftone on command (native-confirmed) and bare prompts stayed clean photographic.
- **confidence**: validated (fal-confirmed)
- **refs**: M056

### DP-20
- **rule**: Generate fine-scale texture LoRAs at high resolution on fal (1536²+).
- **why**: The halftone/canvas register is fine-scale and fades at low resolution.
- **confidence**: single-run
- **refs**: M056

### DP-21
- **rule**: Build coverage phrases (assisted-prompt suffixes) from medium/processing vocabulary only. Leave time of day, weather, season, lighting and camera position to the user. If a lighting term is truly needed, put it first so later prompt text can override it, tell the artist, and test the assisted prompt against contradicting prompts ("at noon", "no windows") before shipping.
- **why**: A coverage phrase starting "at twilight with glowing light beams and haze" led to artist feedback that outputs were "always at night". Mean luminance over 3 prompts × 2 seeds: 95.6 with the phrase, 117.3 without (+23%), 122.7 with "in bright daylight" (+28%). A sunlit-kitchen prompt rendered at night.
- **confidence**: single-run (measured)
- **refs**: M166

### DP-22
- **rule**: Judge Krea2 texture/processing LoRAs on Turbo at a scale sweep (1.0/1.3/1.6), not at 1.0. Expect the deploy scale at 1.3–1.6 and check over-drive there with eyes on the subject; pair with a texture phrase in the assisted prompt.
- **why**: A checkpoint scored 2/3 on Raw for a smear texture; on `fal-ai/krea-2/turbo/lora` at 1.0 it scored 0–1 ("clean digital painting"); at 1.3 smear returned on ~half; at 1.6 smear on 5/6 and RGB fringing on two. Turbo's distillation regularizes away high-frequency texture; palette and light survive.
- **confidence**: single-run
- **refs**: M055

### DP-23
- **rule**: When a style LoRA trained on a text-heavy dataset (>50% images with text) inserts gibberish into prompts that don't ask for text, use a targeted negative ("random text, illegible nonsense words, gibberish lettering, scribbled fake words") rather than a blanket "text" negative, and lower default strength to ~0.80–0.85. Root fix: recaption so text presence is promptable (e.g. lead text-bearing captions with "a text-heavy collage") and lower rank.
- **why**: The targeted negative only matches LoRA-added gibberish, so user-requested text survives; the strength drop reduces the bias that creates it. Diagnose by sampling portrait/object prompts with no text request.
- **confidence**: unvalidated (no measured numbers)
- **refs**: M053

### DP-24
- **rule**: For Klein 9B high-LR style runs, if shipping a checkpoint past the text-artifact onset, add the gibberish negative ("gibberish text, fake signature, watermark, illegible glyphs") at inference.
- **why**: The text-artifact checkpoint was still usable with a negative prompt; color/subject drift had not yet appeared.
- **confidence**: single-run
- **refs**: M145

### DP-25
- **rule**: Deploy Ideogram v4 LoRAs on `ideogram/v4/lora` with `expansion_model=None`. The endpoint has no negative prompt field, so suppressing spurious text depends on checkpoint choice; add inline exclusions ("no animals", "no other people") in the positive prompt.
- **why**: `Medium` and `Large` expansion injected legible signage text into every scene, and `Medium` weakened the style (portrait → photoreal). `supports_negative=False`.
- **confidence**: validated (all three expansion settings tested)
- **refs**: M140, M039

### DP-26
- **rule**: Validate prompted (diegetic) text on the actual fal endpoint, not training samples. On `ideogram/v4/lora`, prompted text is per-seed unreliable; prompts that reference signs/screens/banners/ratings will render garbled text roughly half the time.
- **why**: Training samples render text legibly because the config's `unconditional_lora_path` runs a CFG negative pass; the fal endpoint doesn't apply it. Across 15 prompted-banner samples, ~half near-legible, ~half garbled. Unusual words get pulled to strong real-world priors (e.g. "PACK" → "PAY").
- **confidence**: single-run (15 samples)
- **refs**: M140

### DP-27
- **rule**: When a LoRA behaves differently on the training pod than on the fal endpoint, alternate hypothesis tests (conditioning mismatch vs weight application). Known case: fal `ideogram/v4/lora` only partially applies ai-toolkit LoRA weights; take that to fal support / a key-format diff, not a retrain.
- **why**: Native-describe captions fixed conditioning alignment but the endpoint still scored identically to the previous version; the pod rendered the costume at every checkpoint, the endpoint at none (dark/wrap direction survived, costume-specific layers didn't).
- **confidence**: single-run (four training versions)
- **refs**: M038

### DP-28
- **rule**: The serving pipeline must auto-retry on "Failed to load or apply the provided LoRA weights" from fal.
- **why**: Working adapters failed intermittently (~1 in 4 in a batch) and succeeded on resubmit — a transient cold-load race.
- **confidence**: single-run
- **refs**: M039

### DP-29
- **rule**: Handle content-adherence misses (strong dataset priors overriding abstract prompts) prompt-side: replace abstract nouns with concrete visual nouns, state counts, and add inline exclusions. Group/crowd priors are the hardest to override.
- **why**: Abstract prompts drifted to dataset priors (a structure became a dog; a newborn became a dog-skull mask; a lone figure became a group). Concrete rewrites fully fixed two of three; "single lone figure" was only partial.
- **confidence**: single-run
- **refs**: M039

### DP-30
- **rule**: For crisp pixel art, add a deterministic post-process: nearest-neighbor downscale to the logical pixel grid → palette-quantize (16–32 colors, optional Floyd–Steinberg dither) → nearest-neighbor upscale. Tune logical width and palette to the dataset.
- **why**: Turned mushy Klein output crisp with no retrain; ~224 px/32 colors to ~176 px/24 colors looked right for one dataset.
- **confidence**: validated ("proven" on the project)
- **refs**: M010

### DP-31
- **rule**: Deploy Klein 9B base LoRAs meant for photo restyle (ctrl_img) on `fal-ai/flux-2/klein/9b/base/edit/lora` (image-to-image; supports negatives). `fal-ai/flux-2/klein/9b/base/lora` is text-to-image only. Restyle sweet spot ~1.1–1.3; >1.4 goopy.
- **why**: Schema: `prompt`, `image_urls`, `loras: [{path, scale}]`, `guidance_scale`, `num_inference_steps`, `negative_prompt`; ~$0.02/MP, input resized to 1 MP. `scripts/fal/inference.py --base klein-9b-base-edit --image LABEL:PATH`.
- **confidence**: single-run
- **refs**: M167

### DP-32
- **rule**: To ship two PEFT LoRAs to a surface that accepts only one, merge by concatenation (B along rank, A along rank, each scale folded into its A block; ranks sum). Use `scripts/merge_loras_peft.py`, not the kohya-convention `merge_loras.py`. Re-sweep the merged file's deploy scale from scratch and check every criterion; don't accept/reject on pixel diff.
- **why**: Reconstruction error 8.6e-07. Merge-of-one at 1.0 still differed from the original at 1.3 by ~10/255 mean (fp16 requantization + chaotic sampler) — different, not worse. Stack scales 1.3/0.6 baked in → merged deployed best at 1.0; at 1.1 one criterion dropped to 2/4, at 1.2 to 0/4; 2.0 far worse. Merged rank 96 @1.0 matched the stack (texture 2.00, interiors 7/7). 654 MB.
- **confidence**: validated (multi-seed comparison)
- **refs**: M168

### DP-33
- **rule**: On fal, a LoRA entry at `scale: 0.0` is not a no-op. Build single-LoRA baselines as single-entry requests.
- **why**: `[{A,1.3},{B,0.0}]` differed from `[{A,1.3}]` by mean 19.5/255 at the same seed. The endpoint is deterministic (same lora + seed twice = 0 diff).
- **confidence**: single-run
- **refs**: M168

### DP-34
- **rule**: Krea2 LoRAs can be trained on Krea-2-Raw and deployed on `fal-ai/krea-2/turbo/lora` at scale ~1.0, with identity/subject descriptors in prompts. Where Raw quality matters (craquelure, dark grounds, diversity), generate on Raw; use Turbo for the public endpoint.
- **why**: A portrait style LoRA (rank 32, lr 1.5e-4, EMA on, anchored trigger, 87 curated images) won at step 2500 @ Turbo 1.0 with a two-tier Raw/Turbo deploy. A character LoRA shipped at Krea2 step 2000 on Turbo @1.0 with a coverage phrase.
- **confidence**: validated (two projects)
- **refs**: M147, M038

### DP-35
- **rule**: For character LoRAs where framing can expose an unwanted feature (e.g. a covered face), add a required coverage phrase to the assisted prompt; keep a phrase-less runner-up at higher scale for surfaces that can't carry the phrase.
- **why**: Portrait framing leaked a full face without the phrase "heads fully wrapped in black fabric, no face visible". Runner-up for phrase-less surfaces: a later checkpoint at 1.25.
- **confidence**: single-run
- **refs**: M038

### DP-36
- **rule**: For a pixel-art Ideogram v4 LoRA, serve at ~1.2 with a short style cue in the assisted prompt (e.g. ", detailed pixel art,"). Validate on the app's real production prompts.
- **why**: Style held flat across 0.8–1.4; the production path was validated on 8 real prompts × 2 (crisp, dark-lock fixed, text controlled).
- **confidence**: validated (production-path test)
- **refs**: M039, M169

### DP-37
- **rule**: To rank checkpoints or LoRAs on fal, use capability sampling: a fresh seed per image, ≥10 images per model, 5+ prompts of varied complexity (training-format match, novel single subject, multi-subject, architectural, organic/soft, an edge case). Use pinned-seed A/B only for diagnostic questions (strength sweeps, "did X change"). Judge the set, write results as rates ("8/10 vs 6/10"), and favour prompt variety over seed count.
- **why**: A "best checkpoint" verdict built mostly on one pinned seed (56 images, 14 checkpoints, seeds 42+123) was rejected as unrepresentative. Capability sampling at ~$0.20 per LoRA is cheap.
- **confidence**: single-run
- **refs**: M170

### DP-38
- **rule**: Validate with the app's REAL raw prompts (verbatim from its logs or manifest), through the real product path if possible. If they degrade, A/B the same scenes in the caption dialect; if that restores quality, add an LLM normalization step that rewrites app prompts into the caption dialect (plus lighting words) before the endpoint call.
- **why**: A LoRA that passed hand-written validation failed on the app's abstract lore prompts across three checkpoints and two bases: mode-lock to the dominant mode, figure melting, seed-pair convergence, text leak. A decisive A/B cost ~$0.40; normalization flipped scenes to daylight on the live path. Production-only findings: on Ideogram, prompts naming a display/screen/sign produced giant gibberish letters (the normalizer must avoid text-referencing nouns), and benign prompts hit a content-filter false positive (the pipeline needs retry/rephrase).
- **confidence**: validated (confirmed on the live product path)
- **refs**: M171

### DP-39
- **rule**: Sweep strength BEFORE comparing checkpoints on an endpoint, and calibrate a per-base starting scale. fal "1.0" is not ai-toolkit's sample "1.0"; when fal output looks weaker than training samples, raise strength before suspecting the training or the base.
- **why**: fal loads through diffusers (different alpha/rank handling, possibly quantized base, possible partial key coverage). Confirmed on a Klein 9B style LoRA: near-base output at 1.0, fixed by raising strength. On MiniMax-H3 (`minimax/h3/text-to-video/lora`, range 0–4) the style appeared only at ~2.5; three batches (~$7) compared checkpoints at an unswept 1.0 and the apparent differences partly dissolved. CONFLICT across bases (starting points, not universal): Klein 9B t2i ~1.4 (one LoRA's default was 1.5); Flux.2-dev ~1.0 (MF-13); Krea2 Turbo ~1.0; Qwen-Image-Edit-2511 winners at 1.0 with >1.25 blowing out on one project, but a token-text leak only cleared at ≥1.4 on another (DP-41); MiniMax-H3 ~2.5.
- **confidence**: validated (Klein confirmed; other bases single-run)
- **refs**: M172

### DP-40
- **rule**: Validate deploy across the aspect ratios users will actually render, with fresh seeds, not only the training aspect.
- **why**: A Flux.2-dev LoRA trained on square + phone-widescreen images was clean at 1024² and 4:3/3:4 but distorted full-body figures at 16:9 (halo edges, feet not touching ground). The first "no distortions" call used 2 pinned seeds at square only. Deploy guidance became square or mild aspects; generate then outpaint/crop for 16:9/9:16.
- **confidence**: single-run
- **refs**: M173

### DP-41
- **rule**: On text-strong bases, sweep scale before blaming a checkpoint for a token printed as text. Under-scaled LoRAs let the base read the token as lettering.
- **why**: On `fal-ai/qwen-image-edit-2511/lora` a leetspeak instruction token printed huge at 0.6–0.8, residual at 1.0–1.2, clean from 1.4 on two checkpoints; above ~1.4 colours drifted to monochrome. Recommended band was 1.3–1.5.
- **confidence**: single-run
- **refs**: M174

### DP-42
- **rule**: Before ruling out a "hot" checkpoint, sweep LOW scales (0.8–1.0) too.
- **why**: A checkpoint ruled out for recomposing at 1.4 held at 0.8–1.0 and became the pick at 0.9. Hot checkpoints differ widely: one was usable at 1.0–1.4 (break 1.6), another only 0.8–1.1 (every source becomes the same texture at 1.6+).
- **confidence**: single-run
- **refs**: M085

### DP-43
- **rule**: On fal edit endpoints, don't force `image_size`; omit it or request the input's true aspect (multiples of 16). Check output dimensions before judging.
- **why**: Forcing `landscape_4_3` on portrait sources made Klein edit checkpoints collapse earlier and inflated a layout-correlation metric. At native aspect all finalists held layout (corr 0.85–0.92) and collapse thresholds roughly held.
- **confidence**: single-run
- **refs**: M085

### DP-44
- **rule**: For per-frame edit-LoRA video, temporal jitter isn't fixed by lowering strength or picking seeds. Use optical-flow stabilisation driven by the source's own flow, with an adaptive gate so fast motion doesn't smear.
- **why**: Jitter (×1000): source floor 2.9; strength 1.0/0.9/0.8 → 15.7/15.0/14.1; per-frame 4-seed pick 15.0; flow-stabilised 8.5; pick + stabilised 8.3. Blend a=0.9 with gate exp(−(d/0.06)²) gave 8.4 with no smear, while a=0.5 smeared fast motion. Holding only the fine band barely helped (14.8): the jitter is broad-band redraw ("boil").
- **confidence**: single-run
- **refs**: M017

### DP-45
- **rule**: For edit LoRAs used on video, vary the prompt per frame: use the bare cue on frames with no person or near-blank frames (e.g. luma > 225); a figure phrase makes the model draw a figure on blank frames.
- **why**: ", the figure glowing" drew a full glowing figure on blank frames; the per-frame prompt was the cleanest result on the test clip.
- **confidence**: single-run
- **refs**: M017

### DP-46
- **rule**: When a covered/masked/wrapped character breaks identity on close framing, test an assisted-prompt coverage phrase at the clean scale before sweeping scale or retraining. To find the failure, use face-forcing prompts and ask the judge explicitly about eyes/nose/brows per figure.
- **why**: Faces leaked at every scale below 1.25; 1.25 sealed faces but melted fabric and moved skin leaks to the neck. Appending a coverage phrase sealed 6/6 at 1.0 with no artifacts. A generic "coverage_breaks" rubric under-reported.
- **confidence**: single-run
- **refs**: M175

### DP-47
- **rule**: For dark/low-contrast styles with soft "goopy" subjects, go UP to ~1.3 scale and add a gentle rim-light cue ("lit by a strong rim light that separates it from the background"). Don't lower the scale, raise guidance, or use "crisp/sharp/high contrast" wording.
- **why**: 0.5–0.9 made the subject a dark blob; ~1.3 was sharpest, 1.5 drifted. Guidance 5→7 had no effect; a "blurry, soft…" negative changed the scene; an aggressive sharpness prompt produced chrome wireframe and killed the style.
- **confidence**: single-run
- **refs**: M176

### DP-48
- **rule**: Keep time-of-day or lighting terms out of a fixed assisted-prompt suffix unless the condition should apply to every generation. If a texture register is weak at the clean scale on Krea2 Turbo, try a texture phrase before raising scale.
- **why**: Light words in the shipped suffix imposed night on every generation (+23% luminance shift), which the artist flagged; removing them fixed it. On Krea2 Turbo, scale 1.3 alone scored ≤0.75 on texture, while 1.3 + a texture phrase (or 1.6 without) scored 2.00.
- **confidence**: single-run
- **refs**: M085

### DP-49
- **rule**: Deploy levers (prompt phrases, scale) amplify what's in the weights; they can't create a register the weights never learned. Verify the register with a reference-calibrated judge on an early checkpoint.
- **why**: Where the register bound, a texture phrase and scale 1.6 restored it; where it never bound, neither did anything at 1.3/1.6/2.0. More steps on the same captions didn't help either (4000–5000 were worse).
- **confidence**: single-run
- **refs**: M086, M085

### DP-50
- **rule**: Restyle LoRAs: simplify busy inputs (blur + posterize + flatten) before applying; raising scale won't overcome a high-information input.
- **why**: A dense photoreal city barely restyled even at scale 2.4, while simple inputs (portrait, object on plain background) restyled strongly at ~1.2. Reduction rescues the subject, not the environment (BR-18).
- **confidence**: single-run
- **refs**: M041

### DP-51
- **rule**: Restyle through the Klein 9B base edit endpoint is subtler than the ctrl_img training samples suggest; sweep up to ~2.0 before deciding a checkpoint is weak. The trigger may not gate the effect on the endpoint, and a descriptive phrase can act as the effective trigger.
- **why**: A Klein restyle checkpoint needed ~1.6–2.0 on `fal-ai/flux-2/klein/9b/base/edit/lora`, versus 1.2 for another project's restyle LoRA. Note the spread: other checkpoints of the same project were picked at 0.9 and 1.2–1.4 (DP-42).
- **confidence**: single-run
- **refs**: M085

### DP-52
- **rule**: When deploying Krea2, train on Raw and validate on Krea-2-Turbo (`fal-ai/krea-2/turbo/lora`, starting at scale 1.0); Raw training samples aren't the deploy output.
- **why**: The winner was picked on three independent signals: Raw Gemini fidelity (2.78 vs Klein's 2.22), Turbo deploy renders, and multi-seed capability consistency (signature fired on 12/12 including bare/group). On Turbo: 0.8 less chrome/more matte, 1.25 max intensity, 1.5 over-drives. A Raw-sample logotype leak did not reproduce on Turbo.
- **confidence**: single-run in these files (the memory index lists it as a recurring rule)
- **refs**: M150, M085

### DP-53
- **rule**: Test character/archetype style LoRAs on rigid objects and group scenes before promising them; state the usable subject domain in deploy notes.
- **why**: On both Klein and Krea2 the archetype fired on single figures/creatures/portraits/fantastical scenes, not on rigid machines/food (car, ramen) or fully on photo groups. Subject-only collage captioning likewise rendered a portrait instead of a guitar at every checkpoint (hard-surface subjects overridden by a creature/portrait-heavy prior).
- **confidence**: single-run (two projects)
- **refs**: M150, M082

### DP-54
- **rule**: Weakly learned signature elements may still be promptable when named explicitly; desaturating prompt words (fog, mist, clouds) need higher scale to express a saturated style. Set the scale floor from muted prompts and the ceiling from faces.
- **why**: Default scale 1.5 for one Klein LoRA: fog only expressed the signature at ~1.5 (photographic at 1.25–1.4), portrait skin washed out at 2.0. An under-learned geometric overlay appeared when asked for directly. The v2 fix for an under-learned element is to add or up-weight those images, not raise rank.
- **confidence**: single-run
- **refs**: M063

### DP-55
- **rule**: Keep Klein LoRAs in PEFT format (`lora_A`/`lora_B`, no alpha) for fal Klein endpoints; never convert to kohya. If output looks like the plain base while the raw file works, suspect a broken load, not scale. Merge with `scripts/merge_loras.py` (PEFT- and kohya-aware; put the PEFT LoRA first as `--lora_a`, default `--out-convention match_a`) or a PEFT-native concat. To blend two checkpoints of the same LoRA, average the identical-key tensors 0.5/0.5; concat/sum doubles the delta.
- **why**: Converting to kohya made fal silently ignore the LoRA (near-base photoreal output). Krea2 Turbo's `loras:[{path,scale}]` schema does take kohya, so this is endpoint-specific. History: an earlier note had the convention backwards and produced broken merges; `merge_loras.py` used to be kohya-only.
- **confidence**: validated (confirmed working)
- **refs**: M177

### DP-56
- **rule**: Retry fal LoRA loads with backoff when several workers fetch a large LoRA at once.
- **why**: Large Qwen LoRAs intermittently failed with "Failed to download LoRA weight: Downloaded file was not a safetensors file", even after a warm-up upload. `scripts/fal/inference.py` now retries this error 4× with backoff.
- **confidence**: single-run
- **refs**: M017

### DP-57
- **rule**: Krea2 LoRAs are trained on `krea/Krea-2-Raw` but deployed on `fal-ai/krea-2/turbo/lora`. Always finish with a Turbo run on the best checkpoints, and judge on Turbo outputs. The endpoint has NO `guidance_scale`, `num_inference_steps` or `negative_prompt` field. `enable_safety_checker` defaults to true; set it to false for skin or face LoRAs. Up to 3 LoRAs, scale 0–4.
- **why**: Distillation can render the same LoRA differently, so Raw samples are not the deployment output. Klein, by contrast, is trained, sampled and deployed on the same base. The Krea2 recipe of rank 32 / lr 1.5e-4 has won five style projects, peaking at 2000–2500.
- **confidence**: validated (repeated across Krea2 projects)
- **refs**: M178, M095

### DP-58
- **rule**: Sweep Krea2 Turbo scale by register. Grade, palette and texture styles usually ship at 1.0. Structural or geometric styles: sweep to at least 1.6 before judging. Portraits may need a lower cap (about 1.4). Deploy with the full anchor + token phrase; the bare token alone may not fire on Turbo.
- **why**: A grade style was clean at 1.0–1.3, forms stretched at 1.4–1.5, distorted at 1.75 and collapsed at 2.0. A structural (mirror-shard) style rendered only crack lines over a single subject at 1.0–1.2 on Turbo, though its Raw samples were fully fragmented, and needed 1.6. Faces distorted at 1.6–1.8. That style's bare token never fired on Turbo.
- **confidence**: validated for the 1.0 grade case (multiple projects); single-run for the 1.6 structural case
- **refs**: M097, M095

### DP-59
- **rule**: Sweep Klein 9B t2i deploy scale on fal (`fal-ai/flux-2/klein/9b/base/lora`). Observed sweet spots were about 1.25–1.4, and 1.0 or below usually under-fires.
- **why**: Style 1: default 1.25. Below 1.0 base materials leaked through; above 1.5 surfaces crushed to near-black. Style 2: sweet spot 1.4, flat and graceful to 1.8; at 1.0 or below it washed out and the base leaked a literal reading of the prompt. Style 3: the script default of 1.4 worked with no sweep.
- **confidence**: validated (three projects)
- **refs**: M156, M043, M097

### DP-60
- **rule**: A solid black fal output (mean pixel 0.0) is the NSFW safety checker, not a failed render, and it is not counted as an error. Detect it by pixel mean and rerun with `--disable-safety-checker` (`enable_safety_checker: false`). LoRAs trained on any skin or body content trip false positives on some seeds.
- **why**: "A hand with pink nail polish on a table" came back black on one seed. The same prompt and seed with the checker off gave a normal image.
- **confidence**: validated (re-render confirmed)
- **refs**: M179

### DP-61
- **rule**: For edit or restyle deploy tests on `fal-ai/flux-2/klein/9b/base/edit/lora`, omit `image_size` so the output keeps the input dimensions. Ask what `image_size` the deploy app actually sends. Check output dims against source dims before judging. Compute preservation metrics only between images of the same aspect. Judge texture from 1:1 crops, not thumbnails or montages.
- **why**: A forced `landscape_4_3` squashed every portrait source to 1024x768 across 10+ checkpoints. A 64x64 layout correlation reads about 0.4 across mismatched aspects even when the layout is intact. Native renders looked "subtle" in thumbnails, and a montage badly understated an edit that a native crop showed was strong.
- **confidence**: single-run
- **refs**: M180, M043

### DP-62
- **rule**: The right edit-mode scale depends on the source. For photographic scenes, sweep the low end (0.6–1.2) and word the prompt to preserve ("... preserve the <subject> and composition, <anchor>, <trigger>"), not "restyle as". Near-abstract sources tolerate higher scales. Expect fragile abstract inputs to collapse first. Add a gibberish-text negative if the trigger leaks as text or watermarks.
- **why**: A t2i style LoRA restyled with no paired training. A near-abstract source held structure at 1.4–1.8. A real photo fully recomposed into abstraction at 1.4 or above, and its sweet spot was 1.0–1.2. A restyle LoRA's edit sweet spot was 1.1–1.3: under-baked below 1.0, goopy above 1.4.
- **confidence**: single-run
- **refs**: M043, M069

### DP-63
- **rule**: If outputs match the dataset's documentation style but not the artist's form-language, the form-language is probably promptable but not baked. Try adding a descriptor to the deploy prompt before retraining. Add a text negative if longer prompts start leaking labels.
- **why**: Subjects had been captioned by their literal biomorphic form, so a plain prompt gave a literal object in the right finish. Adding "biomorphic organic sculpture" to the prompt unlocked it on fal at scale 1.25, with no retrain.
- **confidence**: single-run (verified on fal)
- **refs**: M156

### DP-64
- **rule**: On endpoints that expand prompts server-side (e.g. `ideogram/v4/lora` with `expansion_model`), name every omission-bound trait in the deploy prompt. Never validate with expansion "None" and terse prompts.
- **why**: The expansion invented appearance details for figures the prompt left undescribed, overwriting what the LoRA owned. With the trait named in the prompt, expansion Medium, and scale 1.0, the LoRA rendered it fully. Expansion "None" with terse prompts gave garbage conditioning even with no LoRA.
- **confidence**: single-run
- **refs**: M068

### DP-65
- **rule**: If prompts reverse-engineered from an artist's outputs don't reproduce the look, try adding the recurring caption noun (e.g. the class word every caption used). If that fixes it, tell users to include the word.
- **why**: Reverse-engineered prompts had been told to strip "automatic LoRA elements", and none of 24 A/B images reproduced the target look. The leading hypothesis is that the recurring caption noun is the cue.
- **confidence**: unvalidated (the file calls it a leading hypothesis)
- **refs**: M181

### DP-66
- **rule**: For high-saturation style LoRAs, write default and assisted prompts in light and color language. Avoid haze words (fog, mist, haze, pale, muted, overcast, dawn, bare "open sky"). Treat atmospheric prompts as a known weak spot, not a checkpoint failure.
- **why**: These words suppressed the saturated signature, sometimes all the way to base-model output, even with the trigger present. Raising scale (1.4 → 1.6–1.75) to compensate was suggested but not verified.
- **confidence**: single-run (the scale bump is unvalidated)
- **refs**: M182

### DP-67
- **rule**: When a request names a body side (left/right hand or elbow) and the image has no text or handed objects, check each render. Deliver a horizontally mirrored copy of the wrong-handed ones instead of rerolling, and say which are mirrored.
- **why**: On `fal-ai/krea-2/turbo/lora`, "her left elbow ... left hand" was obeyed in 3 of 10 renders. Left/right is a weak axis for diffusion models.
- **confidence**: single-run
- **refs**: M183

### DP-68
- **rule**: Validate Kontext edit LoRAs in diffusers, not on fal; fal's Kontext endpoint renders near-base. Before concluding a texture was under-learned, sweep strength above 1.0. Probe with inputs in the artist's control dialect. Check every degree or dial phrase at the actual deploy strength, not only in training samples.
- **why**: At 1.0 the halftone was faint and inconsistent. At 1.6 it gave clean regular dots with colors intact, and at 2.0 the dots bled. A degree-captioned phrase that fired at 1.0 in training samples was nearly inert at the deploy strength of 1.6. Checkpoints oscillated every 250–500 steps.
- **confidence**: single-run
- **refs**: M024

### DP-69
- **rule**: Restyle through the FLUX.3 Klein base edit endpoint needs about 0.2-0.4 more LoRA strength than text-to-image, and a short neutral edit prompt such as "the scene". Ask for 2 or more outputs. If one strength must serve both, raise it only until text-to-image starts to blow out.
- **why**: On two runs text-to-image topped out at 1.2-1.4 while edit needed 1.2-1.6. At the text-to-image strength, edits changed one object and about half came back unchanged. A descriptive subject in the edit prompt anchored the photo and suppressed the LoRA. Both deploys were raised by 0.2 as a compromise.
- **confidence**: validated (two runs)
- **refs**:

### DP-70
- **rule**: A FLUX.3 Klein style trigger can print as text in the image, and on this base it doesn't fade with training. A random non-word trigger reduces it; a deploy strength of 1.5 or more suppresses most of it. A text negative prompt helps on ordinary prompts but not where the image has a place for text (a licence plate, a sign): there, name the text in the prompt.
- **why**: Word-like triggers printed in about 1 in 9 samples on a text-heavy set without fading. Random triggers still printed late in training and on about 1 in 8 rear-view car plates. A text negative cut one run from 1/24 to 0/24 but did not stop plate text; naming the plate text fixed 8 of 8. Across 144 renders at strength 1.5 or more, no printed trigger appeared. This contradicts RV-25 (a transient leak) for this base.
- **confidence**: validated
- **refs**:

### DP-71
- **rule**: The FLUX.3 Klein distilled LoRA endpoint loads base-trained LoRAs, but its best strength is not a fixed offset from base. Sweep it separately, or deploy on base.
- **why**: One run calibrated at 1.5 on base and 1.6 on distilled; another was best near 1.4 on base and 1.2 on distilled; a third fragmented subjects more at distilled 1.4 than at base 1.3. One of 8 deploys used distilled, and the user went back to base for consistency.
- **confidence**: validated (three runs)
- **refs**:


## 7-teardown

### TD-01
- **rule**: Tear down at the end of the configured run, not mid-run; keep optimizer .pt files until the user has picked a checkpoint and closed the run.
- **why**: Deleting the optimizer at teardown forced an optimizer-cold resume when the user wanted more steps.
- **confidence**: single-run
- **refs**: M184

### TD-02
- **rule**: After a run completes, delete local `optimizer_*.pt` files from the output folder. Keep the newest one only if a pod died mid-run and you will resume (rename it back to `optimizer.pt` in save_root). Don't set `save.save_optimizer: false`; mid-run resume depends on it.
- **why**: The trainer writes one unsuffixed `optimizer.pt`; `scripts/remote/transport.py` renames it to `optimizer_{step}.pt` on every sync, leaving ~350 MB per cycle. One cleanup found 168 files = 37 GB of a 91 GB output folder across 20 runs. Nothing in inference, sampling, merging or fal upload reads them.
- **confidence**: validated
- **refs**: M185

### TD-03
- **rule**: Before pruning checkpoints, record the winner (and runner-up) with its step and fal-hosted URL in the run's outcome/deploy notes. Pruned runs can't be re-swept or resumed; a fal-hosted URL can restore a deleted pick.
- **why**: Bulk prunes deleted all non-winner checkpoints and optimizer files, so later re-comparisons needed retraining. One later-needed checkpoint was recovered by re-downloading it from its fal URL and checking sha256.
- **confidence**: single-run
- **refs**: M186, M085, M117

### TD-04
- **rule**: Keep the pulled `output/<run>/` folder, including the `optimizer_<step>.pt` files. `down` and `watch` pull optimizer state, which makes a torn-down run resumable. When a dead pod has zero artifacts, use `down --force`.
- **why**: Resume needs the checkpoint plus the optimizer; without the optimizer, resume starts cold.
- **confidence**: single-run
- **refs**: M120, M124


## v2-loop

### V2-01
- **rule**: Order v2 levers dataset-first: (1) cut images that contradict the style, (2) raise the share of the under-bound feature, (3) only then raise rank. Use a fixed anchor for generalization problems, not for missing features.
- **why**: v2 applying cut-daylight + glow-heavy rebalance + rank 48 + "dark fantasy" anchor fixed both the generalization and the missing glow; v1's root cause was dataset signal, not capacity/lr.
- **confidence**: validated
- **refs**: M002

### V2-02
- **rule**: When the model axis is proven not to be the problem (same failure across several bases), stop swapping base models and fix the data.
- **why**: Three bases learned the same face-replacing behavior from face-covering targets; Qwen-Image-Edit was then fixed as the base and v3 work moved to target curation.
- **confidence**: validated
- **refs**: M049

### V2-03
- **rule**: Before training v(n+1) to "fix" v(n), get the artist's feedback on what they liked about v(n). If they liked it, default to the smallest change ("keep X, add Y") and ship v(n) first. After shipping a new version ask: "Compared to the previous one, what did you lose that you wanted to keep?"
- **why**: v4 achieved its technical goal (5/5 distinct materials per seed) but the artist preferred v3: the symbol/character layer was gone ("it almost felt like an alphabet") and outputs looked "more cartoonish/3D".
- **confidence**: single-run
- **refs**: M079

### V2-04
- **rule**: When a new version flips an aesthetic the artist liked, check the new run's earlier checkpoints (transition zone) before retraining.
- **why**: Steps 1000–1250 of the new run were identified as the candidate zone where the old structural behavior still dominates while the new property begins to appear.
- **confidence**: unvalidated
- **refs**: M079

### V2-05
- **rule**: For artist A/B between candidate checkpoints, send the artist the .safetensors files rather than proxy-testing; proxy-test only to filter out catastrophic candidates first.
- **why**: Proxy tests need the artist's exact prompts (rarely complete) and paid inference; sending files costs nothing and gets the only judgment that matters.
- **confidence**: single-run
- **refs**: M079

### V2-06
- **rule**: To strengthen a weak register in a multi-register LoRA, first neutralize any anchor word that primes the dominant register (e.g. drop the medium word), then up-weight the weak register's folders (×2–4 num_repeats).
- **why**: An `abstract painting` anchor primed the painterly register and eroded halftone; switching to `mixed media` (with rank 96 and 1440 buckets, digital ×2) produced genuine three-register fusion (winner step 1750, halftone 5/9 present).
- **confidence**: single-run
- **refs**: M056

### V2-07
- **rule**: When an Ideogram v4 LoRA control prompt is invaded early, a lower LR (2.5e-5 vs 5e-5) widens the clean band.
- **why**: At lr 5e-5 the peak was ~step 1000 and a no-people control was invaded from 1250 and never recovered; at 2.5e-5 the peak band widened to 1000–1400 with no collapse.
- **confidence**: single-run
- **refs**: M081

### V2-08
- **rule**: Before concluding a goal is "data-bound", check that you have tried genuinely different caption strategies, not variations of one idea.
- **why**: Six failed variants all described the panels somehow; the untried subject-only strategy worked on the same 22 images (CP-24).
- **confidence**: single-run
- **refs**: M082

### V2-09
- **rule**: When adding images to fix artist notes (light, interiors), check that the additions also carry the core register. Otherwise the fix can erase the signature. If you can't get register-carrying examples, ship the older model for the register, or stack it with the newer one.
- **why**: Two versions that fixed light control and interiors both lost the texture signature and were torn down unshipped; the shipped answer stacked the older texture LoRA (@1.3) with the newer behavior LoRA (@0.6) on one request.
- **confidence**: single-run
- **refs**: M085, M187

### V2-10
- **rule**: To resume a torn-down remote run from local checkpoints: `preflight`, `provision` and `sync`, then upload two files into the remote job dir (`/workspace/runs/<run>/output/<job_name>`). The first is the step-suffixed checkpoint. The second is the local `optimizer_<step>.pt` renamed to `optimizer.pt`. Then `launch <run-name> --resume`, and check that the first `watch` shows the seeded step, not 0.
- **why**: `sync` does not upload `output/`, so a fresh pod starts at step 0 unless seeded. Verified on a Krea2 resume at step 2100.
- **confidence**: validated ("verified working")
- **refs**: M120

### V2-11
- **rule**: For a paired edit LoRA's v2, fix an under-represented look by reweighting its pairs (e.g. ×3), not by adding more target-texture data. An edit LoRA's winner can land well past 3000 steps, so resuming to extend is worth reviewing.
- **why**: The old look was missing because its 20 pairs were only 21% of the mix. v3 reweighted them ×3 and halftone arrived at strength 1.0 by 5250 (v2 had needed 1.6). Separately, a Qwen-Edit-2511 print LoRA resumed 3000 → 5500 and won at 5500 on fal `qwen-image-edit-2511/lora` at 1.4.
- **confidence**: single-run
- **refs**: M024


## model-facts

### MF-01
- **rule**: FLUX.2-dev is non-commercial unless the user holds a commercial FLUX.2-dev license. Ask before recommending it for paid work; with no license, prefer Klein 9B when the work is rendered on fal (fal's hosted endpoint covers commercial use of what it generates; Klein 9B's own licence is non-commercial), and otherwise a base whose licence allows commercial use. A user who holds the license can use FLUX.2-dev commercially, and Klein 9B is still a reasonable choice on cost and speed.
- **why**: Older notes treated Flux.2-dev as non-commercial for everyone. That changed only for an operator who confirmed a commercial license in 2026-06. Licensing is per user, not per platform.
- **confidence**: validated (license terms), adjusted for multi-user use
- **refs**: M158, M032

### MF-02
- **rule**: Flux.2-dev supports the same `ctrl_img` edit path as Flux.2 Klein (swap `name_or_path` + `arch`, keep the paired dataset/config); Kontext is not needed for Flux.2 edits. Its non-distilled prior renders more skin micro-texture than Klein 9B's distilled prior, at the cost of a much larger model.
- **why**: Swapping to Flux.2-dev improved skin on close frontal faces vs Klein 9B, though it introduced other failures (face replacement, trigger leak, over-cook after ~1000).
- **confidence**: single-run
- **refs**: M032, M005

### MF-03
- **rule**: Qwen-Image-Edit preserves untouched regions and identity better than Klein 9B or Flux.2-dev for add-an-effect edits, but its base prior can already be bold; compare against the step-0 sample.
- **why**: Qwen-2509 fixed head replacement and eye blobs seen on Flux.2-dev; the base at step 0 already produced bold face-covering pieces, which capped delicacy.
- **confidence**: validated
- **refs**: M005

### MF-04
- **rule**: Qwen-Image 2.1 edit LoRAs have a NON-COMMERCIAL license and no fal LoRA endpoint (render via diffusers elsewhere). fal qwen-image-edit-2511 LoRA renders used guidance 4.5, 28 steps.
- **why**: Recorded inference setup for a set of shipped edit LoRAs; flag the 2.1 license before any paid use.
- **confidence**: single-run
- **refs**: M135

### MF-05
- **rule**: Krea2 is Qwen-Image lineage and text-strong; un-captioned marks at consistent positions tend to be filled with lettering on Raw sampling.
- **why**: See BR-05/BR-06; glyph slots became logotypes on Raw and letterforms on an under-populated branch.
- **confidence**: validated
- **refs**: M031

### MF-06
- **rule**: Few-step distilled (Turbo) endpoints trade seed diversity for speed: seeds move fine detail, not identity.
- **why**: See DP-08; scale-0 base control showed the same convergence.
- **confidence**: single-run
- **refs**: M188

### MF-07
- **rule**: Krea2 full precision (`quantize: false`) needs an H200 141 GB; it won't fit H100/A100 80 GB without quantizing, which adds softness.
- **why**: Stated in the pixel-art investigation.
- **confidence**: single-run
- **refs**: M010

### MF-08
- **rule**: Ideogram v4 is a text-specialist base; style LoRAs on it are more prone to baked gibberish text overlays than Klein or Krea2.
- **why**: Observed checkpoint-dependent text leak (see RV-26).
- **confidence**: single-run
- **refs**: M140

### MF-09
- **rule**: Klein 9B binds a word-like leetspeak trigger as an invisible style token; Krea2 Raw (Qwen3-VL text encoder + Qwen-Image VAE) can render the same trigger as literal text early in training.
- **why**: See RV-25.
- **confidence**: validated
- **refs**: M146

### MF-10
- **rule**: Klein 9B and Flux.2-dev (non-distilled) are the crispest deployable bases for fine detail; Krea2's only fal LoRA deploy is the distilled Turbo endpoint, which is softer.
- **why**: Stated from the pixel-art bake-off and Turbo texture tests.
- **confidence**: single-run
- **refs**: M040

### MF-11
- **rule**: MiniMax-H3 (`arch: minimax_h3`) is guidance-distilled: never straight-train it. Use `do_guidance_loss: true`, `guidance_loss_target: 3.5`, `timestep_type: shift`, the training adapter via `assistant_lora_path` (`ostris/minimax_h3_training_adapter/minimax_h3_training_adapter_v1.safetensors`; ref2va has its own), network `linear: 16` (32 ok for style+motion) and `network_kwargs.ignore_if_contains: ['adaln_proj']`.
- **why**: ai-toolkit's in-app doc says direct training breaks the guidance distillation, and the first run here was invalidated by it. The adapter is faster but breaks down over long runs; contrastive guidance is slower but stable; upstream ships both. `do_guidance_loss` adds an unconditional forward pass (~+35% step time). A checkpoint containing `adaln_proj...lora_A` means the ignore rule was missed.
- **confidence**: validated (documented upstream)
- **refs**: M116

### MF-12
- **rule**: MiniMax-H3 config facts: `name_or_path: "Comfy-Org/MiniMax-H3"` (not `MiniMaxAI/MiniMax-H3`); `model_kwargs.sample_audio: false` for video-only runs; `cache_text_embeddings: true`; frames must be 17n+5 (5, 22, 39, 56, 73, 90, 107…); native 24 fps; bucket divisibility 32; 4:3 material trains at 1024×768; the pipeline ignores `guidance_scale`; default 28 inference steps.
- **why**: The MiniMaxAI repo name 404s the DiT/TE/VAE at warming after the pod is billing. `sample_audio` defaults true and renders audio from an untrained stream. The text encoder is 32B, so caching is the biggest memory lever. Non-17n+5 frame counts are silently trimmed. CONFLICT inside the file: the config section says `quantize: false` / `quantize_te: false` (weights already int8-ConvRot + nvfp4-AWQ); the upstream default block shows `quantize: true` with `qtype: convrot8` / `qtype_te: nvfp4`, described as a no-op. Both treat quantization as already present.
- **confidence**: single-run
- **refs**: M189

### MF-13
- **rule**: Flux.2-dev LoRAs on `fal-ai/flux-2/lora` over-drive at lower strength than Klein: start sweeps near 1.0.
- **why**: 8 scales × 3 prompts × 2 seeds: 0.6–0.8 soft; 1.0 clean; 1.25 gibberish text on text-prone objects (dataset had residual watermark text); 1.5–1.75 saturation and shape degradation; 2.0 shape collapse; 2.5 catastrophic. This is now the `flux2-dev` default in `scripts/fal/inference.py`.
- **confidence**: single-run
- **refs**: M190

### MF-14
- **rule**: Qwen-Image-Edit-2511 rescales the reference internally, so outputs come back shifted/zoomed. Request a true-aspect output size or omit `image_size`; for video, register each output to its source before temporal stabilisation.
- **why**: Documented in the community and measured: mean ty −19 px, scale-y 1.026, tx +6 px, varying per frame (|Δty| median 2.2 px, p90 5.4 px), i.e. whole-frame shake. A 768×1344 output didn't match the 9:16 source. Registration plus a stabiliser took a jitter score from 15.7 to 7.7.
- **confidence**: validated (community-documented + measured)
- **refs**: M017

### MF-15
- **rule**: MiniMax-H3 fal endpoint (`minimax/h3/text-to-video/lora`): `prompt_expansion_mode` defaults to `balanced` and rewrites the prompt (check the returned `expanded_prompt` for the trigger); there's no negative prompt, CFG or step count, so mitigations must live in captions or checkpoint choice; disable `enable_safety_checker` (default true); native generation is 480P/768P only (2K/4K are upscales); `loras: [{path, weight_name, scale}]`, scale 0–4.
- **why**: Endpoint inspection during the first H3 deploy. Pricing/sec: 480P $0.0625, 768P $0.075, 2K $0.1625, 4K $0.20.
- **confidence**: single-run
- **refs**: M116

### MF-16
- **rule**: Ideogram 4.0 is JSON-native. With Magic Prompt/expansion OFF (raw model, fal `ideogram/v4/lora`) use structured JSON; set expansion to None/Off whenever sending JSON; render text/layout-heavy JSON at 2K and downscale; keep text-element `desc` short and purely visual. Check runtime settings and reproduce at the user's resolution before theorizing about prompt geometry.
- **why**: Live test on fal: expansion left on re-expanded the JSON and scrambled text; at 704×1056 headlines clipped and small text garbled even with correct JSON, while the same prompt at 2K was clean; a sentence-like `desc` printed as a garbled line. Bbox margins and normalization were blamed first and were not the cause. Schema basics: `high_level_description` / `style_description` / `compositional_deconstruction` (background first), `photo` XOR `art_style`, bbox `[y_min,x_min,y_max,x_max]` on a 0–1000 grid, uppercase `#RRGGBB` palettes.
- **confidence**: single-run
- **refs**: M191

### MF-17
- **rule**: Qwen-Image 2.1 (`arch: qwen_image_2`, shift timesteps, guidance 3) has a NON-COMMERCIAL license and no fal LoRA endpoint (inference needs diffusers with an ai-toolkit→diffusers LoRA conversion, or ComfyUI). It trains faster than Qwen-Image-Edit-2511 and learns the look earlier.
- **why**: ~2.3 s/step vs ~3.1 s/step for 2511 on H100; the look appeared at step 250, while blank-frame behaviour came later (~1500–1750).
- **confidence**: single-run
- **refs**: M117

### MF-18
- **rule**: For a distinctive style far from photographic priors (structural + material, or fleshy-organic), prefer Klein 9B over Flux.2-dev.
- **why**: Project 1: Dev bound the matte surface only at about 2000 (Klein: 500), never produced a clean turnaround, and its pods kept being preempted. Project 2: Dev drifted to a clean sci-fi robot, crashed (EMA + qfloat8 out of memory), cost twice as much, and washed out to near-base by 2000. Klein's weaker prior lets the LoRA through.
- **confidence**: validated (two projects)
- **refs**: M156, M069

### MF-19
- **rule**: Don't train a style LoRA on a turbo/distilled base (e.g. z-image-turbo) when the goal is "prompt any subject in my style". Use a non-distilled base (or Klein 9B). See the base-choice note at top: this file's preference for Dev was later superseded by MF-18.
- **why**: A z-image-turbo style LoRA collapsed subject diversity and controllability. A low-capacity distilled base lacks the range to render far-from-dataset subjects.
- **confidence**: single-run
- **refs**: M192

### MF-20
- **rule**: Ideogram 4: `ideogram-ai/ideogram-4-fp8` is gated, so request access per account before provisioning. Transformer about 9B (fp8, dequantized to bf16 at load). The TE is stock Qwen3-VL-8B-Instruct, frozen. H200 runs it unquantized. fal serves LoRAs at `ideogram/v4/lora`: plain-text prompt, `expansion_model` (None/Medium/Large), `rendering_speed` instead of guidance/steps, up to 3 LoRAs. Check fal's catalog, not the local wrapper's base list.
- **why**: An unauthorized token 403'd at model load ($0.60). A missing fal path had been wrongly asserted from the wrapper's list.
- **confidence**: single-run
- **refs**: M068

### MF-21
- **rule**: Qwen-Image 2.1 (`arch: qwen_image_2`, `Comfy-Org/Qwen-Image-2.1`, not gated) does T2I and edit in one checkpoint; it edits when the dataset has a `control_path`. fal's `fal-ai/qwen-image-2.1` endpoints have no `loras` input, so test LoRAs in diffusers (`QwenImage21Pipeline`). ai-toolkit keeps ComfyUI's fused `img_mlp.gate_up`. To load in diffusers, copy lora_A to both halves and split lora_B rows [gate; up]. ComfyUI loads the LoRA as-is.
- **why**: Facts as of 2026-10-09. Transformer about 7B (bf16 14 GB). Qwen3-VL-8B TE (bf16 17.5 GB), about 35 GB download per pod. UI defaults: timestep `shift`, guidance 3.0. Unquantized bf16 fits on H100.
- **confidence**: single-run
- **refs**: M193

### MF-22
- **rule**: FLUX.3 Klein (`arch: flux3`) trains on `black-forest-labs/flux-3-image-klein-base`. The repo is gated: accept its terms with the training HF account before provisioning. The loader rejects the step-distilled `flux-3-image-klein` and pre-quantized packages. Proven style recipe: unquantized (`quantize: false`, `quantize_te: false`), 1024 px, batch 1, rank 64 (alpha 64), lr 1e-4, adamw8bit, 3000 steps, EMA off, `timestep_type: shift`, `model_kwargs.match_target_res: true`, caption dropout 0.05, save every 125 and keep every save, samples at 28 steps and guidance 3.5. `ctrl_img` sample prompts are plain text (no `<Picture 1>` syntax). `scripts/remote/launch.py` must list `flux3` in `_needs_xet`.
- **why**: About 5.5B DiT, Qwen3-VL-4B text encoder, FLUX.2 VAE. 20 style runs over 11 datasets used this recipe apart from rank, bucket, steps and save cadence; 9 shipped. Rank 64 beat rank 32 in all 4 side-by-side runs (r32 printed the trigger longer, bled the dataset into untriggered prompts or blobbed subjects), and 8 of the 9 shipped picks were rank 64. Peak memory barely moves with rank. The token 403'd until the gate was accepted. FLUX.2 Klein's `timestep_type: weighted` / `match_target_res: false` rule does NOT carry over to FLUX.3.
- **confidence**: validated (20 runs; the rank result is 4 sweeps)
- **refs**: style runs 2026-11-10 to 11-28

### MF-23
- **rule**: On FLUX.3 Klein base at lr 1e-4 the style's look shows by step 250, but don't pick early: review the whole 3000-step run and put candidates at 1250-3000. A fine-texture peak a judge finds near 750 has never been the pick. Edit/restyle through `ctrl_img` looks weak in training samples partly because of strength: check edits on fal at 0.2-0.4 above the text-to-image strength before calling edit weak.
- **why**: Picks across 9 shipped style LoRAs: step 1250 in 5, 2000, 2500, 3000 in 2 (both final saves); none earlier. On the first run the register judge peaked at 750 and grain collapsed by 1000, yet the user picked 2000. Later rankings started from 1250 after the first 1250 pick, so that cluster is partly anchored. Neighbouring saves can rank far apart (dips at 1750-2250 on three runs). Late signs: the trigger printed as text, and untriggered bleed grew from 2500. Loss is flat noise after 500.
- **confidence**: validated (9 picks; the 1250 cluster is partly anchored)
- **refs**: style runs 2026-11-10 to 11-28

### MF-24
- **rule**: fal serves FLUX.3 Klein base LoRAs at `blackforestlabs/flux-3/klein/base/text-to-image/lora` and `blackforestlabs/flux-3/klein/base/edit-image/lora` ($0.035/MP; `scripts/fal/inference.py --base flux3-klein-base` / `flux3-klein-base-edit`). The distilled endpoints `blackforestlabs/flux-3/klein/text-to-image/lora` and `.../edit-image/lora` cost $0.012/MP and take no guidance, steps or negative prompt. Turn `enable_prompt_expansion` off; it defaults on and rewrites the prompt. A base-trained LoRA needs strength above 1.0: sweep 0.8-1.8 in steps of 0.2, then 0.1 around the best, and expect 1.2-1.6. Licence: FLUX Kommunity License v1.0. Outputs may be used commercially only by "Qualifying Users" (under $5M annual revenue) who filter or review outputs; commercial fine-tuning or distribution needs a paid BFL licence.
- **why**: Endpoints and licence read from fal's schemas and the model card on 2026-11-14. Shipped strengths were 1.1, 1.2, 1.2, 1.4, 1.4, 1.4, 1.6 on base and 1.6 on distilled (median 1.4). At 1.0 subjects stayed close to the base model on every swept run; from 1.6-1.8 they melted, and near 2.0 the image collapsed. The safety checker blacked out 11 of 128 renders on one sweep, so turn it off for sweeps.
- **confidence**: validated (8 deploys)
- **refs**: fal endpoint schemas and the model card, 2026-11-14; style runs to 2026-11-28

### MF-25
- **rule**: MiniMax-H3-Image (`arch: minimax_h3_image`, `Comfy-Org/MiniMax-H3-Image`, ungated; the official repo is `MiniMaxAI/MiniMax-H3-Image`) is distilled to 6 steps with no CFG, and there is no undistilled base. Train with the adapter `assistant_lora_path: ostris/minimax_h3_training_adapter/minimax_h3_image_training_adapter_v1.safetensors`, `network_kwargs.ignore_if_contains: ['adaln_proj']`, `quantize: true` with `qtype: convrot8` and `qtype_te: nvfp4` (these match the pre-quantized files), and `cache_text_embeddings: true`. Sample at guidance 1 and 6 steps. Edit prompts reference inputs as `<Picture 1>`. `timestep_type` is ignored (the arch fixes the six distilled sigmas), and caption dropout is skipped while embeddings are cached. `scripts/remote/launch.py` must list `minimax_h3_image` in `_needs_xet`. `p_h3_image` is a different model (PrunaAI's 8-step fine-tune with its own adapter).
- **why**: 33B DiT with a Qwen3-VL-32B text encoder. At 2048 px, 3000 steps took about 2 h (2.35 s/step) on an H100 SXM with no OOM. The style showed by step 250, but prompts were obeyed only from about 1250. Judge scores were flat from 1000 to 3000, and rigid objects stayed rigid. The anchor/trigger text printed onto objects at every step. Edit restyle kept composition best of the three bases tried on that dataset. The upstream default rank is 16; this run used 32.
- **confidence**: single-run
- **refs**: one style run, 2026-11-10

### MF-26
- **rule**: Read the licence before offering MiniMax-H3-Image to anyone else. Its Community License (2026-11-10) excludes the EU, UK, South Korea and the USA. Any hosted service offered to third parties needs MiniMax's prior written authorisation, as does use above $1M annual revenue. Commercial products must show a visible "MiniMax-H3-Image" credit, and outputs may not be used to improve other models. fal has no H3-Image LoRA endpoint (`minimax/h3-image/text-to-image` and `/edit` take no `loras`), so test LoRAs in ComfyUI or on a pod.
- **why**: Read from the licence and fal's catalog on 2026-11-14. A hosted LoRA app for a US class can't offer this base as the licence is written. This is a reading of the clauses, not legal advice.
- **confidence**: unvalidated
- **refs**: licence and fal catalog, read 2026-11-14
