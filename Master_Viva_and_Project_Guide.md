# Easy Plain-English Viva & Project Guide (`DODA` vs. `DODA++`)
**Group G-29 · Computer Vision (Fall 2026, FAST-NUCES Islamabad)**  
**Base Paper:** *DODA: Adapting Object Detectors to Dynamic Agricultural Environments in Real-Time with Diffusion* (WACV 2026)

> [!TIP]
> **How to Read This Guide:**  
> Everything below is written in **simple, everyday words**—no confusing PhD jargon. Whenever our project or paper uses a fancy technical name, Section 2 translates it into normal English first!

---

## 1. The Whole Project in Plain Everyday Words (Read This First!)

Imagine you want a drone camera to fly over a wheat farm and draw boxes around every wheat head so a farmer knows how much wheat is growing.

1. **Our Starting Point:**  
   We took a fast object-detector AI called **`YOLOv8n`** and trained it on **`140` real photos of a wheat farm in Canada**. On Canadian wheat, it works great (**`89.3%` score**).
2. **The Problem:**  
   When we test that **exact same Canadian YOLO** on wheat farms in **Japan, Australia, or China**, its score crashes badly (down to **`32.8% – 41.3%`**)! Why? Because wheat in other countries can be golden instead of green, packed `110+` heads in one photo, super tiny (`<24 pixels`), covered in dark shadows, or blurry from wind. And farmers don't have time to manually draw thousands of boxes on every new farm!
3. **What the Base Paper (`DODA`) Tried to Do:**  
   Notice: **`DODA` is NOT the wheat detector!**  
   * **`DODA` = An AI Photo Painter** (like Midjourney/Stable Diffusion for wheat).  
   * **`YOLO` = The Wheat Detector** (the AI that draws boxes around wheat).  
   `DODA` takes just **`15` unlabeled photos** from the new farm in Japan (just raw photos—zero human boxes!), learns Japan's colors/lighting, paints **fake ("synthetic") Japanese wheat photos** where we already know where the boxes are, and uses those fake photos to update `YOLO`.
4. **What WE Did (`DODA++` — Our Improved System):**  
   When we ran Official `DODA`, we found **3 big mistakes** in how it paints and labels fake wheat photos. We fixed all 3 mistakes, painted much cleaner fake photos on our GPU, and updated our Canadian `YOLO`—getting way higher accuracy and much better wheat counts on unseen farms and bad weather, **still using zero human labels from the new farms!**

![Real Photos From Our Dataset Showing Why Canadian YOLO Fails on Other Farms](/C:/Users/DELL/.gemini/antigravity/brain/31dc27f8-68db-44e6-94b1-bbac138264bb/domain_shift_6grid.png)

---

## 2. Simple Dictionary of Every Tough Word (Zero Jargon!)

Whenever a teacher uses one of these words—or sees an acronym on your slides—here is what it **actually** means in plain words:

| Tough Word / Acronym | Simple Everyday Meaning | What It Means in Our Project |
| :--- | :--- | :--- |
| **Source Domain (Source Farm)** | The **old farm** where we DO have human-drawn box labels. | **Canada (`Usask_1`)** — `140` training photos + `40` validation photos. |
| **Target Domain (Target Farm)** | The **new farm** we want our AI to work on, where we have **NO** box labels. | **Japan (`Utokyo`), Australia (`UQ`), and China (`NAU`)**. |
| **Domain Shift** | When test photos look very different from training photos (different lighting, color, size, weather), confusing the AI. | Canadian wheat is green & medium-sized; Japanese/Chinese/Australian wheat is golden, tiny, crowded, shadowed, or windy. |
| **Domain Adaptation (Unsupervised)** | Teaching an old AI to work on a new farm **without** manually labeling boxes on that new farm. | Using `15` unlabeled Japan photos to upgrade our Canada YOLO. |
| **Data Leakage (Target Leakage)** | Accidentally "cheating" by letting the AI peek at labeled answers from the test farm during training. | We have **0% leakage**: our starting YOLO only ever saw Canada labels, never Japan/Australia/China labels. |
| **Synthetic Image** | A **fake computer-generated photo** painted by an AI generator instead of snapped by a real camera. | The fake Japanese wheat photos painted by `DODA` / `DODA++`. |
| **Diffusion Model (`LDM`)** | An AI painter that starts with pure grey TV-static noise and cleans away the noise step-by-step (`18–25` steps) until a realistic photo appears. | `DODA-wheat-resnet.ckpt` (`3.56 GB` file, `301 Million` weights). |
| **Euler Steps (`sample_steps`)** | How many cleanup brush-strokes the Diffusion painter takes to turn static noise into a photo (`18–25` steps). | More steps = cleaner photo, slightly slower (`25` steps in benchmark, `18` in live app). |
| **VAE & "Latent Space" (`64×64`)** | Painting directly on `256×256` pixels is slow on a small GPU. So a tiny helper (**VAE**) shrinks the canvas `4×` smaller to **`64×64`** ("latent space"), Diffusion paints there fast, and the VAE blows it `4×` back up to **`256×256`**. | `64 × 4 = 256`! That is why `DODA` always outputs `256×256` photos. |
| **ControlNet / Layout Mask (`LI2I`)** | A **coloring-book stencil** given to the Diffusion painter: a black square with solid Red/Green/Blue rectangles telling Diffusion *"paint wheat heads inside these exact rectangles!"* | Lets us control **where** wheat heads appear in the fake photo so we automatically know their box coordinates! |
| **`FrozenViTCLIP` & `[CLS]` Vector** | **CLIP** is an AI made by OpenAI that looks at a photo (`224×224`) and summarizes its overall look/color/lighting into **one list of `768` numbers** (called the `[CLS]` vector). **"Frozen"** just means we don't retrain CLIP. | Reads `1` unlabeled Japan photo $\rightarrow$ outputs `768` numbers telling Diffusion *"paint golden ripe Japanese wheat, not green Canadian wheat!"* |
| **Graph Coloring** | A simple rule for coloring touching shapes on a map: if Box A touches Box B, **never** give them the same color (make one Red, one Green, one Blue) so they don't blend into one big blob. | Used in **Our Fix 1** so overlapping wheat boxes stay separate! |
| **Pre-Training vs. Fine-Tuning** | • **Pre-Training:** Teaching a blank AI from scratch (`100` epochs on Canada).<br>• **Fine-Tuning:** Taking that already-smart AI and gently updating it for a few epochs (`12–18` epochs) on new data. | Step 2 = Pre-train on Canada (`source_only.pt`).<br>Step 8 = Fine-tune on synthetic Japan + Canada (`dodapp_final.pt`). |
| **Epoch** | **One full pass** through all images in your training folder. | If you have `370` images and run `12` epochs, YOLO looks at `370 × 12 = 4,440` images total ("image-views"). |
| **Learning Rate (`lr = 0.0005`)** | How big of a change YOLO makes to its brain weights at each step. During fine-tuning we keep it **very tiny (`0.0005`)** so it doesn't destroy what it already learned! | Used in `train_fair.py` and `live_finetune_engine.py`. |
| **Freezing Layers (`freeze = 10`)** | Locking the first `10` layers of YOLO so their weights **cannot change at all** during fine-tuning. | Early layers detect basic sharp edges/lines; locking them stops fake AI textures from ruining YOLO's vision! |
| **Synthetic Drift / Catastrophic Forgetting** | When an AI trains too long on **fake AI photos only**, so it memorizes fake AI smoothness and **forgets** what real camera photos look like! | Why Official DODA crashes from `89.3% → 69.1%` at 15 epochs, and why we mix `140` real Canada photos ("Co-Training")! |
| **Mosaic Augmentation & `close_mosaic`** | **Mosaic:** YOLO glues 4 training photos into 1 grid during early epochs for variety.<br>**`close_mosaic`:** Turns Mosaic **OFF** for the final epochs so YOLO practices on normal single `512×512` photos before testing. | Crucial so YOLO doesn't over-count boxes! |
| **Parameters (`301M` vs. `3.01M`)** | The number of brain connections inside a neural network. | `DODA` painter is huge (`301 Million`, offline only); `YOLOv8n` detector is tiny & super fast (`3.01 Million`, `3.6 ms`!). |
| **Feature Pyramid (`P3, P4, P5`)** | Inside `YOLOv8n`, the image is checked at **3 zoom grids** at once:<br>• **`P3` (`64×64` grid):** Spots **tiny** wheat heads (`<24px`)<br>• **`P4` (`32×32` grid):** Spots **medium** wheat heads<br>• **`P5` (`16×16` grid):** Spots **big** wheat heads | Our Fix 3A (`2×2` shrunk tiny heads) specifically trains the **`P3` tiny-object grid**! |
| **FP16 (Half Precision)** | Storing GPU numbers in `16 bits` instead of `32 bits` — uses **half the GPU memory** and runs **2× faster** with the same quality. | How we fit the huge `3.56 GB` `DODA` model inside your `4 GB` RTX 3050 laptop GPU (`~1.6 GB` used)! |
| **Confidence (`conf = 0.25`)** | How sure (`0%` to `100%`) YOLO must be before drawing a box. At `0.25`, YOLO only draws boxes where it is at least **25% sure** there is wheat. | Kept **identical (`0.25`)** for every model ("Shared Confidence") so the comparison is 100% fair. |
| **NMS (`iou = 0.6`)** | *Non-Maximum Suppression:* If YOLO accidentally draws 2 boxes right on top of the **same** wheat head (`>60%` overlap), NMS deletes the weaker duplicate box. | Standard cleanup inside `YOLO.predict()`. |
| **IoU (Intersection over Union)** | How much a predicted box overlaps the true human box (`0%` = missed completely, `100%` = exact match). Overlap `≥ 50%` (`0.50`) counts as a **hit (True Positive, TP)**. | Used to judge if a predicted box is right or wrong. |
| **`TP` / `FP` / `FN`** | • **`TP` (True Positive):** Correctly boxed a real wheat head.<br>• **`FP` (False Positive):** Drew a box on empty leaves/dirt (hallucination).<br>• **`FN` (False Negative):** Missed a real wheat head completely. | Combined into **F1 Score** (`0–100%`, higher is better). |
| **`mAP@50`** | Overall detection accuracy score (`0%` to `100%`, **higher is better ↑**) across the whole test split at `50%` box overlap. | Our #1 accuracy score in the results table. |
| **Counting `MAE`** | *Mean Absolute Error:* On average, **by how many wheat heads did the AI miss the total count per photo?** (`|Predicted Count - True Count|`, **lower is better ↓**, `0` = perfect count!). | Farmers care hugely about count error! `DODA++` cuts Dense error from `40.7 → 26.7` and Tiny error from `22.3 → 12.4`. |
| **Seeds (`s = 0, 1, 2`)** | Training every model **3 separate times** with 3 different random starting shuffles (`0, 1, 2`) and averaging the 3 scores (`Mean ± Std`) to prove we didn't just get lucky once! | `8` variants $\times$ `3` seeds = `24` trained models in `models/fair/`. |
| **Our Fancy Fix Code-Names** | • **`TQ-LI2I` = Fix 1** (`2×2` Tiled Quarters + Graph Coloring)<br>• **`TL-CBR` = Fix 2** (Canada YOLO Box Check + Cleaning)<br>• **`MS-PBD` = Fix 3** (Shrunk Tiny Grids + Shadow/Blur Weather) | Just short labels we put in the report/slides for Fix 1, Fix 2, and Fix 3! |

---

## 3. What Official `DODA` ("THEM" — The Base Paper) Did

Let's look **only** at what the base paper (`DODA`) did first, before any of our changes:

### Step-by-Step: Official `DODA`
1. **How They Trained Their Diffusion Painter (`DODA-wheat-resnet.ckpt`):**
   * They took `3,657` big `1024×1024` European wheat photos from the GWHD dataset.
   * They chopped each `1024×1024` photo into **`9` zoomed-in `512×512` pieces** (each piece only had ~`6 to 12` big close-up wheat heads!).
   * **Important Mistake:** In their script (`prepare_wheat_trainset.py` line 65), **they threw away every crowded piece where more than 3 boxes overlapped (`n_lay <= 3`)!**
   * They shrank each zoomed piece to **`256×256`** and trained `DODA` to paint zoomed-in `256×256` wheat photos. *(We downloaded and used their exact `3.56 GB` trained `DODA` file!)*
2. **How They Used `DODA` on a New Farm:**
   * Created a black `512×512` square and threw ~`30` random Red, Green, or Blue rectangles onto it (`make_layouts.py`).
   * Squashed that **entire `512×512` mask (all `30+` boxes!) down into `1` single `256×256` square**.
   * Took `1` sunny unlabeled photo from the new farm $\rightarrow$ fed into CLIP (`224×224`) $\rightarrow$ got `768` style numbers.
   * Let `DODA` paint `1` blurry `256×256` fake photo, stretched it back to `512×512`, **assumed every single box was painted perfectly without checking**, and trained YOLO on **only fake photos for just `1` epoch**!

### Table 1: Official `DODA` ("THEM") — Exact Image Sizes & Where It Breaks
| Step in Official `DODA` | Input Size $\rightarrow$ Output Size | What Official `DODA` Did | Why This Causes a Problem! |
| :--- | :---: | :--- | :--- |
| **1. Training `DODA` Painter** *(done by authors)* | `1024×1024` $\rightarrow$ cut `512×512` sub-crops $\rightarrow$ **`256×256`** | Trained `DODA` **only** on zoomed-in close-ups (`6–12` big heads) with `≤ 3` overlaps. | `DODA` **only** knows how to paint big close-up spikes—never tiny full-field spikes or heavy crowds! |
| **2. Making the Box Mask** | **`512×512`** $\rightarrow$ shrunk to **`256×256`** | Put **all `30–168` boxes of a whole field** onto 1 mask with random `R/G/B` colors, then shrank `2×` to `256×256`. | Spikes shrink **`4×` smaller** than `DODA` ever trained on, AND **`22.8%` of overlapping boxes get the same color and melt together!** |
| **3. Target Style Photo (CLIP)** | Target crop $\rightarrow$ **`224×224`** $\rightarrow$ `1×768` numbers | Fed sunny target photo into CLIP; threw away spatial patches, kept only `1` summary list of `768` numbers. | Completely blind to **tiny `<24px` spikes, dark shadows, dusk, and wind motion blur**! |
| **4. Diffusion Painting** | `256×256` mask $\rightarrow$ `64×64` VAE $\rightarrow$ **`256×256`** | Painted the whole field in **1 single `256×256` pass**, then stretched to `512×512` for YOLO. | Blurry mushy spikes; **`517` boxes end up as empty leaves** and **`303` extra spikes have no box**! |
| **5. Fine-Tuning YOLO** | **`512×512`** (`100` fake photos, `0` real) | Trained YOLO for **`1` epoch** on fake photos alone (no real photos mixed in). | `1` epoch barely changes YOLO at all (`86.14% → 86.13%`), yet `15` epochs crashes YOLO to **`69.1%`** from noisy labels & fake textures! |

---

## 4. What WE Did (`DODA++` — "US") Step-by-Step + Our Image-Size Table

Now watch **our clean 8-step conveyor belt** from top to bottom (including where box files live on disk):

### Quick Fact First: Where Are Wheat Boxes Stored on Disk?
* `.jpg` files inside `images/` folders are **plain photos without boxes drawn on them**.
* Every `.jpg` photo has a matching `.txt` file with the **exact same name** inside the parallel `labels/` folder (e.g., `images/source_train/Usask_1_0000.jpg` $\leftrightarrow$ `labels/source_train/Usask_1_0000.txt`).
* Each line inside `.txt` is **1 wheat head**: `0 x_center y_center width height` (numbers between `0.0` and `1.0` — multiply by `512` to get exact pixels on a `512×512` image!).

### Our 8-Step Conveyor Belt (`Step 1 → Step 8`)
1. **Step 1 (Standardize Photos):** Resize raw `1024×1024` farm photos once to **`512×512`**. We have `140` **Canada** photos *with* `.txt` boxes (`source_train`), and `15` **Japan** photos *without* boxes (`target_refs`).
2. **Step 2 (Train "Canada YOLO"):** Train blank `YOLOv8n` for `100` epochs on the **`140` Canada `512×512` photos** $\rightarrow$ save as **`source_only_s0.pt`** ("Canada YOLO").
3. **Step 3 (Get Japan's Style Numbers via CLIP):** Cut a zoomed **`256×256` crop** from 1 unlabeled Japan `512×512` photo $\rightarrow$ CLIP resizes it to **`224×224`** $\rightarrow$ outputs **`1×768` numbers** ("Japan's golden wheat & soil color recipe").
4. **Step 4 (Make 4 Quarter Masks from Canada's `.txt` Boxes — Fix 1):**  
   * **We do NOT use Canadian photo pixels!** We throw away the Canadian `.jpg` photo and **only read Canada's `.txt` box coordinates**.
   * Cut `512×512` coordinates into **4 equal quarters (`2×2` grid)**: `Top-Left`, `Top-Right`, `Bottom-Left`, `Bottom-Right` — each is **`256×256`** and has only **`4 to 14` big boxes**.
   * Pick 4 quarters from our Canada box pool. On **4 pitch-black `256×256` squares**, draw solid `Red`, `Green`, or `Blue` rectangles using **Graph Coloring** so two touching boxes never get the same color!
5. **Step 5 (Generate 4 Sharp Tiles & Glue Into `512×512` — Fix 1):**  
   * Feed those **4 separate `256×256` masks** + **Japan's `768` CLIP numbers** into `DODA` (`64×64` noise $\rightarrow$ `25` steps $\rightarrow$ `4` sharp **`256×256` Japanese wheat photos**).
   * **NOW glue the 4 quarters together (`2×2`)** into **1 crisp `512×512` Japanese wheat photo** (and shift the Right/Bottom box coordinates by `+256` so the boxes match the `512×512` photo!). Repeat `50` times (`200` tiles $\div 4 = \mathbf{50}$ full `512×512` photos).
6. **Step 6 (Check & Clean Boxes with Canada YOLO — Fix 2):**  
   * Run **"Canada YOLO"** (from Step 2) on each `512×512` fake photo: tighten boxes that have real wheat (`1,196`), **delete** empty boxes that only have leaves/dirt (`517`), and **add** boxes for bonus wheat heads painted in the background (`303`).
7. **Step 7 (Make Tiny-Head & Bad-Weather Copies — Fix 3):**  
   * **Fix 3A (Tiny/Crowded):** Take `4` clean `512×512` photos, shrink each `2×` to `256×256`, and glue `2×2` into **1 `512×512` photo** packed with **`~110` tiny `<24px` wheat heads**!
   * **Fix 3B (Weather):** Paint dark diagonal shadows, twilight darkness + camera grain, wind motion blur, and fog onto `512×512` copies!
8. **Step 8 (Fine-Tune YOLO & Run Fast at Test Time):**  
   * Take **"Canada YOLO"**, lock its first 10 layers (`freeze=10`), and fine-tune it on **`[New Synthetic 512×512 Photos + 140 Real Canada 512×512 Photos]`**.
   * **At Test Time (Drone / Web App):** Diffusion and CLIP are **100% gone**! Resize any new photo to **`512×512`** $\rightarrow$ pass into our fine-tuned **`YOLOv8n`** $\rightarrow$ boxes appear in **`3.6 milliseconds`**!

### Table 2: Our `DODA++` ("US") — Exact Image Sizes & Conversions
| Step in Our `DODA++` | Input Size $\rightarrow$ Output Size | What WE Did Differently | Why Ours Works! |
| :--- | :---: | :--- | :--- |
| **1. Standardize Dataset** | `1024×1024` (or any upload) $\rightarrow$ **`512×512`** | Resized all real & test photos to `512×512`; kept `140` Canada labeled, `15` Japan unlabeled. | Clean `512×512` standard across every model, zero target leakage. |
| **2. Build `2×2` Tile Masks (Fix 1)** | `512×512` `.txt` coords $\rightarrow$ **`4 × 256×256` masks** | Split into **4 quarters (`4–14` big boxes each)** + **Graph Coloring** (`R/G/B` never collide). | Each `256×256` mask has **big `35px` close-up boxes**—exact size `DODA` was trained on, `0%` melting! |
| **3. Target Style Photo (CLIP)** | `512×512` Japan ref $\rightarrow$ cut **`256×256`** $\rightarrow$ **`224×224`** | Cut zoomed `256×256` sub-crops from `15` Japan refs before CLIP resizes to `224×224` (`1×768`). | Zoomed crop matches `DODA`'s training crop zoom! |
| **4. Diffusion + `2×2` Stitch (Fix 1)** | `4 × 256×256` masks $\rightarrow$ `4 × 64×64` VAE $\rightarrow$ `4 × 256×256` $\rightarrow$ **`512×512`** | Generated **4 sharp `256×256` tiles** in FP16 on GPU, then glued `2×2` into **1 sharp `512×512` photo**. | `4×` sharper wheat grains & whiskers across the entire `512×512` field! |
| **5. `TL-CBR` Box Check (Fix 2)** | **`512×512`** photo $\rightarrow$ **`512×512`** + cleaned `.txt` | Checked every box with **Canada YOLO** (`0.12` inside mask / `0.38` outside mask). | Deleted `517` empty leaf boxes & rescued `303` extra wheat spikes! |
| **6. Tiny & Weather Copies (Fix 3)** | `4 × 512×512` $\rightarrow$ shrunk `256×256` $\rightarrow$ **`512×512`** | Glued 4 shrunk fields into `512×512` (`~110` tiny heads) + added `512×512` shadow/dusk/blur/fog copies. | Teaches YOLO's `P3` tiny-object grid (`<24px`) AND harsh field weather! |
| **7. Co-Train & Test YOLO** | **`512×512`** (`370` imgs $\times 12$ ep = `4,440` views) | Mixed synthetic Japan + `140` real Canada (`freeze=10`); single `512×512` pass at test time (`3.6 ms`). | Zero synthetic drift (`88.5%` stable) and zero test-time slowdown! |

![Official DODA vs Proposed DODA++ Pipeline Comparison](/C:/Users/DELL/.gemini/antigravity/brain/31dc27f8-68db-44e6-94b1-bbac138264bb/pipeline_diagram.png)

---

## 5. Our 3 Fixes — Explained Through Your Exact Questions!

### Fix 1 (`TQ-LI2I`): `2×2` Quarter Tiling + Graph Coloring

* **Question: *"Wait — if Official DODA takes a `256×256` input, and WE also give it `256×256`, what the hell actually changed?!"***  
  **Simple Answer:** Look at **how many boxes** are crammed inside that `256×256` square!  
  * `DODA` only ever practiced painting **close-up photos of ~`8` BIG `35-pixel` wheat heads** in a `256×256` square.  
  * **Official `DODA` crammed ALL `36+` boxes of the whole field into ONE `256×256` square** — shrinking each box to a tiny `8-pixel` dot, so `DODA` painted blurry mush!  
  * **WE cut the `36`-head field into 4 quarters (`9` heads per quarter) on 4 separate `256×256` squares!** Now each `256×256` square has **9 BIG `35-pixel` boxes** (the exact close-up size `DODA` paints sharply!), and we glue the 4 sharp quarters into one `512×512` photo *after* `DODA` finishes!

* **Question: *"What about overlapping boxes and occlusion — did Official DODA ignore occlusion?"***  
  **Simple Answer:** Official `DODA` only handled **light overlap (`≤ 3` boxes)** because they deleted every crowded training crop with `>3` overlapping layers, AND they picked box colors (`Red`, `Green`, `Blue`) **randomly**! In crowded fields, **`22.8%` (`1,020 / 4,440`)** of overlapping boxes randomly got the **same color** (Red touching Red = one giant Red blob!), so `DODA` painted 1 mutant blob instead of 2 wheat heads. **Graph Coloring** checks touching boxes first and forces them onto **different** colors (`Red` vs `Green` vs `Blue`) so they never melt together!

* **Question: *"Do the boxes telling Diffusion where to paint come from Canada? And do we merge the 4 quarters BEFORE or AFTER Diffusion?"***  
  **Simple Answer:** **Yes, 100% from Canada's `.txt` box pool!** And we pass the 4 quarters **SEPARATELY** into Diffusion first (`4` tiles of `256×256`), then merge/glue them into `512×512` **AFTER** Diffusion finishes painting them!

![Fix 1 Visual Proof — Same-Color Merging & Scale Squishing vs Our 2x2 Tiled Graph Coloring](/C:/Users/DELL/.gemini/antigravity/brain/31dc27f8-68db-44e6-94b1-bbac138264bb/issue1_scale_and_collision.png)

---

### Fix 2 (`TL-CBR` + Source Co-Training): Box Checking + Mixing Real Canada Photos

* **Question: *"How do we check if Diffusion painted empty leaves/weeds instead of wheat grain inside a box?"***  
  **Simple Answer:** Official `DODA` **never checks** what Diffusion painted! We run **"Canada YOLO" (`source_only_s0.pt`)** as an automatic **Quality Inspector** on every generated `512×512` photo:
  1. **Wheat IS inside (`1,196` boxes):** Layout box overlaps a Canada YOLO detection (`IoU ≥ 0.20`, `conf ≥ 0.12`) $\rightarrow$ **Keep it & tighten/snap** the box (`40%` layout + `60%` Canada YOLO box).
  2. **NO wheat inside (`517` boxes):** Canada YOLO sees zero wheat there (just flat leaves/weeds/dirt) $\rightarrow$ **Delete that empty box!**
  3. **Bonus wheat outside all boxes (`303` boxes):** Diffusion accidentally painted an extra wheat head in the background and Canada YOLO is very sure (`conf ≥ 0.38`) $\rightarrow$ **Add a box around it** so student YOLO isn't punished for seeing it!

* **Question: *"Wait — keeping Canada YOLO's confidence as low as `0.12`... wouldn't that spit out tons of garbage false-positive boxes?!"***  
  **Simple Answer:** **No — because we use TWO different rules (`0.12` inside a mask box vs. `0.38` outside)!**
  * **Inside a mask box (`0.12`):** Remember, we *already* told Diffusion *"paint a wheat head right here!"* Because it painted *golden Japanese* wheat (and Canada YOLO only knows *green Canadian* wheat), Canada YOLO might only be `20%` sure (`0.20`) instead of `80%` sure! Requiring **Mask Box + Canada YOLO (`≥ 0.12`) at the exact same spot** works like **Two-Factor Authentication** — keeps real Japanese spikes while still deleting `517` empty leaf boxes (which score `0.00`)!
  * **Outside mask boxes (`0.38` — `3×` stricter!):** Out in the background where there is no mask box, `0.12` is **not allowed**! Canada YOLO must be **`≥ 38%` sure** on its own before adding a bonus box.

* **Question: *"Why put Canada's `140` real photos in AGAIN during fine-tuning if YOLO already trained on them? And won't repeating synthetic photos over `12–17` epochs cause problems?"***  
  **Simple Answer:**
  * **Why repeat the `140` real Canada photos?** Even good AI-generated photos look slightly smoother/faker than a real camera lens. Training `15` epochs on **100% fake photos alone** brainwashes YOLO so it forgets real camera sharpness (**crashes from `89.3% → 69.1%`**!). Mixing the `140` real Canada camera photos in every batch acts like **guardrails**: YOLO already mastered Canada (so Canada doesn't pull it backward), while keeping YOLO anchored to real sharp camera pixels!
  * **Why repeating our synthetic photos for `12–17` epochs is safe:** (1) `517` wrong boxes were already deleted, (2) YOLO's first 10 layers are **frozen (`freeze=10`)**, (3) `140` real Canada photos sit alongside them, and (4) the learning rate is tiny (`0.0005`).

![Fix 2 Visual Proof — Deleting 517 Empty Boxes, Rescuing 303 Extra Spikes & Stopping Epoch Drift](/C:/Users/DELL/.gemini/antigravity/brain/31dc27f8-68db-44e6-94b1-bbac138264bb/issue2_label_noise_and_tlcbr.png)

---

### Fix 3 (`MS-PBD`): Tiny `2×2` Shrunk Grids + Shadow/Wind Weather Copies

* **Question: *"In Fix 3, are we just adding occlusions? And how the hell did `200` diffusion images become `50`, `120`, and `230` images?!"***  
  **Simple Answer:** Fix 3 adds **Tiny/Crowded Scale (`3A`)** + **Bad Weather (`3B`)**! And look at the simple addition showing how `200` quarter-tiles became `50`, `120`, and `230` full `512×512` images:
  ```text
  • 200 small 256×256 tiles ÷ 4 quarters per photo  =   50 full 512×512 Japan Synth Photos (Set G)
  • Fix 3A (Tiny/Crowded):  50 + 40 shrunk Japan 2×2 grids + 30 shrunk Canada 2×2 grids = 120 Photos (Set J: Pure Diffusion, NO Weather)
  • Fix 3B (Bad Weather) : 120 + 50 shadow/blur Japan copies + 60 shadow/blur Canada copies = 230 Photos (Set H: Full DODA++)
  ```

* **Question: *"Why not just add shadows and blur to our real Canadian photos (`I_aug_only`) and skip Diffusion completely?"***  
  **Simple Answer:** **We tested that exact idea (`I_aug_only_control` — zero diffusion)!** On Wind Blur, shadowing/blurring Canada alone got only **`46.3%`**, whereas shadowing/blurring our **Japanese diffusion photos (`H_dodapp_final`)** hit **`66.7%` (`+20.4%` higher!)**; on Shadow, **`72.2%` vs `81.4%` (`+9.3%` higher!)**. Why? Because blurring green whiskerless Canadian wheat only teaches blurred Canadian wheat — you need Diffusion first so YOLO learns what **golden whiskered Japanese wheat** looks like under shadows and wind!

![Fix 3 Visual Proof — Tiny 2x2 Grids, Weather Views & +20.4% Synergy Over Aug-Only](/C:/Users/DELL/.gemini/antigravity/brain/31dc27f8-68db-44e6-94b1-bbac138264bb/issue3_weather_and_multiscale.png)

---

## 6. Dataset Splits, "Why `140` vs `3,657` Is Fair", Epochs Table & Results

### Why Training Base YOLO on `140` Canada Images (Instead of `3,657`) Is 100% Fair!
1. **We did NOT compare our `140`-image model against their `3,657`-image paper numbers!** The DODA authors never published their YOLO weights—only their `3.56 GB` diffusion painter (`DODA-wheat-resnet.ckpt`, trained on `3,657` images). In our benchmark, **BOTH Official DODA and Our `DODA++` use that exact same `3,657`-image diffusion painter AND start from the exact same `140`-image Canada YOLO (`source_only_s0.pt`)!** Same engine, fair race!
2. **`140` wheat photos = `4,244` labeled wheat heads!** Each drone photo has ~`30` wheat heads (`140 × 30.3 = 4,244` boxes), which already reaches **`89.33%`** accuracy on unseen Canadian validation (`source_val`). Plus in GWHD, one single farm (`Usask_1`, Canada) only *has* `200` photos total (`140` train + `40` val).
3. **Did we train on all `410` curated images?** **NO!** Only `140` Canada images trained base YOLO (`+40` Canada val + `15` unlabeled Japan style refs + **`215` strictly unseen test images**).

### Our `410`-Image Curated Benchmark Splits (`datasets/gwhd_doda/`)
| Split Folder | Country / Farm | Real or Weather-Edited? | Photos | Wheat Boxes | Role |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `source_train` | Canada (`Usask_1`) | **Real unmodified** | `140` | `4,244` | Pre-trains base Canada YOLO + co-train guardrails |
| `source_val` | Canada (`Usask_1`) | **Real unmodified** | `40` | `1,174` | Checks Canada accuracy (`89.33%`) |
| `target_refs` | Japan (`Utokyo_1/2`) | **Real (UNLABELED)** | `15` | *(Hidden)* | Gives CLIP Japan's color/lighting style |
| `target_standard_test` | Japan (`Utokyo_1/2`) | **Real unmodified** | `60` | `1,688` | **Test 1:** Normal unseen Japanese farm |
| `stress_1_dense_occlusion` | Australia (`UQ_5/6`) | **Real unmodified** | `40` | `4,440` | **Test 2:** Super crowded (`111` heads/photo!) |
| `stress_2_tiny_multiscale` | China/Aus (`NAU_1, UQ`) | **Real unmodified** | `35` | `1,466` | **Test 3:** Super tiny young spikes (`<24px`) |
| `stress_3_illumination_shadow` | Held-out Japan | **Real + Physical Shadow/Dusk** | `40` | `1,073` | **Test 4:** Harsh diagonal shadow, dusk & glare |
| `stress_4_blur_weather` | Held-out Japan | **Real + Physical Blur/Fog** | `40` | `1,115` | **Test 5:** Strong wind motion blur & morning fog |

---

### Master Training & Epochs Table (Why Different Models Ran `18`, `17`, or `12` Epochs!)
*Notice `Total Photos × Epochs ≈ 4,400` ("Matched Study Budget") — because Set `H` has more photos (`370`) than Set `K` (`240`), running `12` epochs on `H` (`370×12 = 4,440`) and `18` epochs on `K` (`240×18 = 4,320`) means **every model got the exact same amount of GPU study time!***

| Model Name | Fake / Edited Photos | + Real Canada Photos | Total Photos | Epochs | Total Views (`Photos × Ep`) | Frozen Layers |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`source_only` (Canada Base)** | `0` | `140` | `140` | **`100`** | `14,000` | `0` (Trains full `3.01M` YOLO) |
| **`A_doda_1ep` (Official 1-Ep)** | `100` (Official DODA) | `0` | `100` | **`1`** | `100` | `freeze=10` |
| **`K_doda_matched` (Fair DODA)** | `100` (Official DODA) | `+140` | `240` | **`18`** | **`4,320`** | `freeze=10` |
| **`I_aug_only` (No Diffusion)** | `90` (Canada weather+tiny) | `+140` | `230` | **`19`** | **`4,370`** | `freeze=10` |
| **`F_tq_tiled` (Fix 1 Only)** | `50` (`2×2` tiled, uncleaned) | `+140` | `190` | **`23`** | **`4,370`** | `freeze=10` |
| **`G_tq_tlcbr` (Fix 1 + Fix 2)** | `50` (`2×2` + `TL-CBR` cleaned) | `+140` | `190` | **`23`** | **`4,370`** | `freeze=10` |
| **`J_diffusion_no_photo` (Ours, No Weather)** | **`120`** (`50` `G` + `70` tiny) | `+140` | `260` | **`17`** | **`4,420`** | `freeze=10` |
| **`H_dodapp_final` (Ours Full + Weather)** | **`230`** (`120` `J` + `110` weather) | `+140` | `370` | **`12`** | **`4,440`** | `freeze=10` |
| **Live Web App (`Tab 2` Custom Crop)** | `~130` (`3` new + `36` bank + aug) | `+110–154` | `~280` | **`8`** *(slider)* | `~2,240` | `freeze=10` |

---

### Final 3-Seed Results (`mAP@50` Accuracy ↑  |  `MAE` Count Mistake ↓ in Brackets)
| Test Split | `source_only` | `A_doda_1ep` | `K_doda_matched` | `I_aug_only` | **`J` (Ours, Pure Diff)** | **`H` (Ours, Full)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard Japan (Real)** | 86.1% (3.86) | 86.1% (3.84) | 85.7% (4.62) | 86.1% (3.92) | **88.3%** (3.47) | **89.1%** (**2.48**) |
| **Stress 1: Dense (Real)** | 53.7% (31.65) | 53.7% (30.71) | 54.8% (40.70) | 54.4% (38.80) | **55.8%** (**26.65**) | 55.5% (41.56) |
| **Stress 2: Tiny (Real)** | 32.8% (17.94) | 33.3% (17.58) | 37.4% (22.31) | 36.3% (17.22) | **39.5%** (**12.44**) | 38.1% (15.21) |
| **Stress 3: Shadow** | 68.6% (10.04) | 68.6% (10.29) | 65.4% (8.74) | 72.2% (7.69) | 70.2% (11.26) | **81.4%** (**5.48**) |
| **Stress 4: Wind Blur** | 41.3% (11.40) | 41.7% (10.85) | 59.0% (20.35) | 46.3% (12.55) | 58.8% (6.68) | **66.7%** (**6.50**) |

> [!NOTE]
> **Smart Honest Trade-Off (`J` vs. `H`):**  
> Notice on **Dense sunlit wheat (`111` heads)**, `J` gets a much better count error (**`26.65`**) than `H` (`41.56`). Why? Because training `H` on pitch-dark shadows and heavy blur makes `H` super sensitive to faint hidden edges—so on a sunny crowded field at `conf=0.25`, `H` double-counts some overlapping heads! So **use `J` for sunny crowded counting**, and **use `H` for shadowy/windy weather** (our Web App automatically picks `J` for Dense/Tiny and `H` for Standard/Weather!).

![Results Bar Charts — Accuracy and Counting Error](/C:/Users/DELL/.gemini/antigravity/brain/31dc27f8-68db-44e6-94b1-bbac138264bb/clean_results_bars.png)

![Visual Side-by-Side Proof on Tiny Spikes and Harsh Shadows](/C:/Users/DELL/.gemini/antigravity/brain/31dc27f8-68db-44e6-94b1-bbac138264bb/qualitative_widescreen_2x3.png)

---

## 7. Complete Folder Tree & Plain-English Code Walkthrough

If the teacher says *"Open your project folder and tell me what each folder and `.py` file does"*, here is your exact map:

### A. Visual Folder Tree (`Project/` & `G29_CV_Project_Submission/`)
```text
Project/
├── run_demo.bat                          # Double-click on Windows to open the live Web App!
├── README.md                             # Setup instructions, commands, and results table
├── requirements.txt                      # List of Python libraries needed (torch, ultralytics, streamlit...)
├── yolov8n.pt                            # Blank everyday COCO YOLOv8n starting weights (knows 0 wheat)
├── Final_Project_Report_G29_DODA.pdf     # Our 12-section IEEE/research report PDF
├── Final_Presentation_G29_DODA.pptx      # Our visual 11-slide PowerPoint presentation
│
├── demo/                                 # LIVE WEB APPLICATION
│   ├── app.py                            # Clean 2-tab Streamlit website (Tab 1: Test, Tab 2: Fine-Tune)
│   └── live_finetune_engine.py           # GPU engine that runs Diffusion + TL-CBR + YOLO fine-tuning live
│
├── scripts/                              # ALL TRAINING, DIFFUSION & EVALUATION SCRIPTS
│   ├── download_doda_ckpt.py             # Downloads the 3.56 GB DODA-wheat-resnet.ckpt from Google Drive
│   ├── prepare_dataset.py                # Creates the 410-image GWHD dataset + shadow/blur stress splits
│   ├── diagnose_doda_layout.py           # Calculates the 22.78% same-color box collision bug in DODA
│   ├── make_layouts.py                   # Official DODA's random 3-color full-field mask maker
│   ├── generate_all_doda_sets.py         # Runs Official DODA baseline synthetic image generation (Set A)
│   ├── build_dodapp_tiled.py             # OUR FIX 1: Cuts 2×2 quarters, Graph Colors, runs GPU Diffusion & stitches
│   ├── prepare_dodapp_variants.py        # OUR FIX 2 & 3: Runs Canada YOLO box cleaning + builds Sets F, G, J, H
│   ├── train_fair.py                     # Trains base Canada YOLO & fine-tunes all variants across 3 seeds
│   ├── eval_fair.py                      # Tests all models fairly at 512×512 (outputs mAP@50 and MAE CSVs)
│   ├── eval_utils.py                     # Helper math functions to load .txt boxes and calculate IoU overlap
│   ├── generate_figures.py               # Draws comparison plots fig1..fig5 in results/figures/
│   ├── build_slide_visuals.py            # Draws widescreen grids & pipeline diagrams for slides
│   ├── generate_report_pdf.py            # Generates Final_Project_Report_G29_DODA.pdf
│   ├── generate_presentation.py          # Generates Final_Presentation_G29_DODA.pptx
│   └── build_submission_bundle.py        # Packages clean G29_CV_Project_Submission.zip for Google Classroom
│
├── datasets/                             # ALL REAL & FAKE WHEAT IMAGES + .TXT BOXES
│   ├── gwhd_doda/                        # 410 real curated photos (images/ + labels/ .txt files)
│   └── synth/                            # GPU-generated fake training sets (A_doda_baseline, F, G, I, J, H)
│
├── models/                               # SAVED YOLOv8n WEIGHTS (.pt files)
│   ├── 1_source_only_baseline.pt         # Seed-0 Canada-only YOLO
│   ├── 2_doda_baseline_adapted.pt        # Seed-0 Official DODA adapted YOLO
│   ├── 3_dodapp_nophoto_adapted.pt       # Seed-0 Our DODA++ Pure Diffusion (Set J)
│   ├── 4_dodapp_full_adapted.pt          # Seed-0 Our DODA++ Full + Weather (Set H)
│   └── fair/                             # All 24 multi-seed checkpoints (*_s0.pt, *_s1.pt, *_s2.pt)
│
├── doda_official/                        # OFFICIAL BASE PAPER CODE (UTokyo WACV 2026)
│   ├── cldm/ & ldm/ & DODA/              # ControlNet, Latent Diffusion UNet, VAE, & Euler sampler code
│   ├── configs/                          # YAML settings for DODA's diffusion network
│   └── models/DODA-wheat-resnet.ckpt     # Official 3.56 GB diffusion painter weights
│
├── configs/fair/                         # Tiny .yaml files telling YOLO which train/test folders to read
├── results/                              # Output CSV tables + results/figures/ PNG charts
├── docs/Dataset_Documentation.md         # Official dataset report for Google Classroom
└── Viva_Study_Guides/                    # YOUR PERSONAL STUDY NOTES (kept out of submission .zip!)
```

---

### B. Plain-English Walkthrough of Every Important `.py` File

1. **[prepare_dataset.py](file:///c:/Users/DELL/OneDrive/Desktop/CV/Project/scripts/prepare_dataset.py) — *"The Dataset Builder"***
   * Reads the raw `GWHD 2021` archive (auto-downloads from Hugging Face if missing), resizes `1024×1024` photos to `512×512`, converts boxes into YOLO `.txt` files (`0 xc yc w h`), and saves the 8 splits (`140` Canada train, `40` Canada val, `15` Japan refs, `60` Japan test, `40` Dense, `35` Tiny, plus adds diagonal shadows/dusk/glare to `40` photos for `Stress 3` and motion blur/fog to `40` photos for `Stress 4`).

2. **[diagnose_doda_layout.py](file:///c:/Users/DELL/OneDrive/Desktop/CV/Project/scripts/diagnose_doda_layout.py) — *"The Bug Detective"***
   * Tests Official `DODA`'s random 3-color mask maker on our dataset and counts how many overlapping boxes accidentally get the same color and fuse together—proving the **`22.78%` (`1,020 / 4,440`)** collision bug in `layout_collision_summary.csv`.

3. **[make_layouts.py](file:///c:/Users/DELL/OneDrive/Desktop/CV/Project/scripts/make_layouts.py) & [generate_all_doda_sets.py](file:///c:/Users/DELL/OneDrive/Desktop/CV/Project/scripts/generate_all_doda_sets.py) — *"Official DODA Baseline"***
   * Reproduces Official `DODA`: draws full-field random 3-color masks, squeezes them into single `256×256` passes through `DODA-wheat-resnet.ckpt`, and saves `100` baseline synthetic images (`A_doda_baseline`).

4. **[build_dodapp_tiled.py](file:///c:/Users/DELL/OneDrive/Desktop/CV/Project/scripts/build_dodapp_tiled.py) — *"Our Fix 1 (`2×2` Tiling + Graph Coloring)"***
   * Slices Canada's `source_train` `.txt` files into `256×256` quarters (`4–14` boxes each).
   * Uses `networkx` **Graph Coloring** (`make_native_3layer_mask`) so touching boxes go on different `R/G/B` channels.
   * Loads `DODA-wheat-resnet.ckpt` in **FP16** on GPU, generates `4` `256×256` tiles at a time conditioned on `256×256` crops of `target_refs` (`FrozenViTCLIP`), stitches `2×2` tiles into crisp `512×512` photos, smooths the 4px seam, and saves `TQ_tiled_raw`.

5. **[prepare_dodapp_variants.py](file:///c:/Users/DELL/OneDrive/Desktop/CV/Project/scripts/prepare_dodapp_variants.py) — *"Our Fix 2 (`TL-CBR`) & Fix 3 (`Tiny + Weather`)"***
   * Loads `source_only_s0.pt` ("Canada YOLO") and inspects every image in `TQ_tiled_raw`:
     * Keeps & snaps matched boxes (`conf ≥ 0.12`, `IoU ≥ 0.20`), deletes empty leaf boxes (`517`), and rescues extra background spikes (`conf ≥ 0.38`, `303` rescued) $\rightarrow$ saves **`G_tq_tlcbr`** (`50` images).
   * Shrinks & stitches 4 images `2×2` to create `~110`-head tiny composites $\rightarrow$ saves **`J_diffusion_no_photo`** (`120` images).
   * Adds shadow, dusk, wind blur, and fog copies $\rightarrow$ saves **`H_dodapp_final`** (`230` images).

6. **[train_fair.py](file:///c:/Users/DELL/OneDrive/Desktop/CV/Project/scripts/train_fair.py) — *"The Fair YOLO Trainer"***
   * Has two modes:
     * `source`: Trains blank `yolov8n.pt` on `140` Canada photos for `100` epochs across seeds `0, 1, 2`.
     * `adapt`: Takes `source_only_s{seed}.pt`, locks the first 10 layers (`freeze=10`), and fine-tunes with `SGD (lr=0.0005, mosaic=0.5)` on any synthetic folder (plus `+140` real Canada photos when `--mix_source` is passed).

7. **[eval_fair.py](file:///c:/Users/DELL/OneDrive/Desktop/CV/Project/scripts/eval_fair.py) — *"The Fair Referee"***
   * Tests every `.pt` checkpoint on all 5 test splits using the **exact same settings** (`imgsz=512, iou=0.6`, and `conf=0.25` for Counting `MAE`), averaging across seeds `0, 1, 2`.

8. **[demo/app.py](file:///c:/Users/DELL/OneDrive/Desktop/CV/Project/demo/app.py) & [demo/live_finetune_engine.py](file:///c:/Users/DELL/OneDrive/Desktop/CV/Project/demo/live_finetune_engine.py) — *"Your Live Web App"***
   * `app.py` builds the minimal 2-tab interface (**Tab 1: Test Detector**, **Tab 2: Fine-Tune on Your Crop**).
   * `live_finetune_engine.py` runs end-to-end custom crop adaptation on a `4 GB` GPU without crashing!

---

## 8. Live Web App Demo Guide & Extra Teacher Questions

![Web App Tab 1 — Side-by-Side Testing on Existing Dataset or Custom Upload](/C:/Users/DELL/.gemini/antigravity/brain/31dc27f8-68db-44e6-94b1-bbac138264bb/webapp_tab1.png)

![Web App Tab 2 — Fine-Tuning YOLO on Unseen Crop Photos Live](/C:/Users/DELL/.gemini/antigravity/brain/31dc27f8-68db-44e6-94b1-bbac138264bb/webapp_tab2.png)

1. **Q: *"Walk me through what happens when I upload my own crop photos in Tab 2 and click Fine-Tune!"***  
   **Simple Answer:** *"Your uploaded photos have zero box labels. Our engine cuts `256×256` crops from your photos so CLIP can read your crop's color and lighting style. In **Full Diffusion Mode (~80s)**, `DODA` paints brand-new `2×2` tiled wheat canopies matching your field's look using Canadian box stencils; in **Quick Mode (~45s)**, it uses pre-generated `2×2` diffusion tiles so you don't wait for the `3.56 GB` diffusion file to load. Next, Canada YOLO cleans the boxes (`TL-CBR`), mixes them with our clean support bank and `110` real Canadian photos, and fine-tunes `YOLOv8n` (`freeze=10`) for `8` epochs on GPU—saving your custom `.pt` model and showing **Before vs. After** right on screen!"*

2. **Q: *"How did you fit both a `3.56 GB` Diffusion model AND `YOLO` training on a `4 GB` laptop GPU without crashing?"***  
   **Simple Answer:** *"Two tricks in `live_finetune_engine.py`: First, we run `DODA` in **FP16 half-precision** (`1.6 GB` VRAM instead of `6 GB`). Second, right after `DODA` finishes painting the tiles, we **delete `DODA` from GPU memory (`torch.cuda.empty_cache()`)** before starting `YOLOv8n` training (`1.8 GB` VRAM)—so they never sit in GPU memory at the same time!"*

3. **Q: *"Does your `2×2` tiling make the drone `4×` slower when flying over a real farm?"***  
   **Simple Answer:** *"Zero slowdown! `2×2` tiling and Diffusion only happen **offline** when making training photos. At test time in the field, only `YOLOv8n` runs—taking **`3.6 milliseconds` per photo (`~275 FPS`)**!"*

4. **Q: *"Does `run_demo.bat` re-train all 24 models from scratch?"***  
   **Simple Answer:** *"No—all 24 benchmark models are already trained and saved in `models/fair/`. `run_demo.bat` launches the live Streamlit Web App so you can test those trained models instantly in Tab 1, OR fine-tune a brand-new custom model live on GPU in ~45–80 seconds in Tab 2!"*
