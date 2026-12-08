SigLIP2 Continuous Hard-Sample Optimization v3 (80/20 Hard Train/Val)
=====================================================================

STARTING MODEL
--------------
The existing latest model is treated as Round 01 final:

D:\workspace\siglip2_old_plus_hard_finetuned\best_model

Round 02 therefore starts from that weight.


DATA RULE
---------
Round 01 baseline hard samples stay in:

D:\workspace\different_random_1200\non smoke-t
D:\workspace\different_random_1200\smoke-t

Their ORIGINAL split is preserved exactly from the previous experiment:

Hard Train: 64
  non_smoke = 31
  smoke     = 33

Hard Val: 12
  non_smoke = 6
  smoke     = 6

Do not add new images to those Round-01 baseline folders.

New samples go into explicit round folders, for example Round 02:

D:\workspace\different_random_1200\hard rounds\round_02\non smoke-t
D:\workspace\different_random_1200\hard rounds\round_02\smoke-t

Round 03:

D:\workspace\different_random_1200\hard rounds\round_03\non smoke-t
D:\workspace\different_random_1200\hard rounds\round_03\smoke-t


80/20 SPLIT
-----------
Every new round is stratified independently inside each class:

80% -> Hard Train
20% -> Hard Val

The split uses a deterministic seed and is saved permanently as:

D:\workspace\siglip2_continuous_hard\round_XX\hard_split_manifest.json

Once a round has completed, do not add/delete images in that round folder.
Put later images into the next round.


STAGE A: HARD-ONLY ADAPTATION
-----------------------------
Starting weight:
  previous round mixed/final best_model

Train:
  THIS ROUND Hard Train (80%) only

Validation / early stopping:
  THIS ROUND Hard Val (20%) only

The fixed old Val and fixed Test are evaluated separately after training.
They do not update weights.

Output:
  round_XX\hard_only\best_model


STAGE B: MIXED CONSOLIDATION
----------------------------
Starting weight:
  Stage-A hard_only\best_model

Train:
  Original Train
  + Round 01 Hard Train
  + Round 02 Hard Train
  + ...
  + Current Round Hard Train

Validation / early stopping:
  Fixed Original Val
  + Round 01 Hard Val
  + Round 02 Hard Val
  + ...
  + Current Round Hard Val

IMPORTANT:
A Hard Val image NEVER moves into training in later rounds.

Output:
  round_XX\mixed\best_model

This mixed/final model automatically becomes the next round's starting weight.


FIXED TEST
----------
D:\workspace\CLIP_2class_dataset\test

The fixed test is NEVER used for gradients or early stopping.
It is only used for final comparison after Stage A and Stage B.


EXPECTED FOLDERS
----------------
D:\workspace\
|-- siglip2_old_plus_hard_finetuned\
|   `-- best_model\
|
|-- CLIP_2class_dataset\
|   |-- train\cloud + smoke
|   |-- val\cloud + smoke
|   `-- test\cloud + smoke
|
|-- different_random_1200\
|   |-- non smoke-t\             <- Round 01 baseline only
|   |-- smoke-t\                 <- Round 01 baseline only
|   `-- hard rounds\
|       |-- round_02\
|       |   |-- non smoke-t\
|       |   `-- smoke-t\
|       `-- round_03\ ...
|
|-- siglip2_continuous_hard_pipeline\
|   `-- pipeline files
|
`-- siglip2_continuous_hard\
    |-- state\
    |-- round_02\
    |   |-- hard_split_manifest.json
    |   |-- hard_only\
    |   `-- mixed\
    `-- round_03\ ...


FIRST BUILD (v3)
----------------
cd /d D:\workspace\siglip2_continuous_hard_pipeline
docker compose -f docker-compose.train.yml build --no-cache

You must rebuild once after replacing v2 with v3 because the Python code changed.


CHECK ROUND BEFORE TRAINING
---------------------------
docker compose -f docker-compose.train.yml run --rm -e CHECK_ONLY=1 siglip2-continuous-hard

Expected output includes:

NEW hard this round
  -> Hard Train 80%
  -> Hard Val 20%
Cumulative Hard Train
Cumulative Hard Val

CHECK_ONLY does not train and does not consume history.


TRAIN NEXT ROUND
----------------
docker compose -f docker-compose.train.yml run --rm siglip2-continuous-hard

Or double-click:
03_train_next_round.cmd


WHAT TO COMPARE EACH ROUND
--------------------------
1. Current Hard Val accuracy
   -> generalization to unseen hard samples from this round

2. Old fixed Val accuracy
   -> whether old ability is being forgotten

3. Fixed Test accuracy
   -> stable benchmark across rounds

4. non_smoke -> smoke rate
   -> false smoke alarms

5. smoke -> non_smoke rate
   -> smoke-image misclassification


IMPORTANT
---------
- Do not delete state/hard_history.json.
- Do not modify a completed round's images.
- Do not move Hard Val images into Train later.
- New images after Round 02 completes must go into round_03, not round_02.
