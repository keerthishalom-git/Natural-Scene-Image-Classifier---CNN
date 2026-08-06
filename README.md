# Natural Scene Image Classifier

A CNN image classifier that extends the concepts from Andrew Ng's Deep Learning
Specialization (Coursera) by applying **transfer learning** (MobileNetV2) to a new,
independently-chosen dataset, then deploying it as a live web app.

Classifies photos into: **buildings, forest, glacier, mountain, sea, street**.

---

## 1. Set up your environment

```bash
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Download the dataset

This uses the **Intel Image Classification** dataset (~25,000 images, 6 classes),
available free on Kaggle:

https://www.kaggle.com/datasets/puneet6060/intel-image-classification

1. Download the zip (you'll need a free Kaggle account, or use the Kaggle CLI:
   `pip install kaggle`, then `kaggle datasets download -d puneet6060/intel-image-classification`)
2. Unzip it into a `data/` folder in this project, so it looks like:
   ```
   data/
     seg_train/seg_train/buildings/*.jpg
     seg_train/seg_train/forest/*.jpg
     seg_train/seg_train/glacier/*.jpg
     seg_train/seg_train/mountain/*.jpg
     seg_train/seg_train/sea/*.jpg
     seg_train/seg_train/street/*.jpg
     seg_test/seg_test/<same 6 folders>
   ```

## 3. Train the model

```bash
python train.py
```

This will:
- Load the data with an 85/15 train/validation split
- Train a classification head on top of a **frozen, pretrained MobileNetV2** (10 epochs)
- **Fine-tune** the top layers of MobileNetV2 at a low learning rate (5 more epochs)
- Evaluate on the held-out test set and print a classification report + confusion matrix
- Save the trained model to `model/scene_classifier.keras`
- Save a `training_curves.png` plot (accuracy/loss over time — good to have for interviews)

On a normal laptop CPU, this should take roughly 30–60 minutes total. If you have a GPU
available (including free ones on Google Colab), it'll be much faster.

**If you want to run this on Google Colab instead of locally:**
Upload `train.py` and your unzipped `data/` folder to Colab, install requirements with
`!pip install -r requirements.txt`, and run `!python train.py`. Colab gives you a free GPU,
which speeds this up significantly.

## 4. Run the app locally to test it

```bash
streamlit run app.py
```

This opens a browser window where you can upload any photo and see the model's prediction
and confidence scores for all 6 classes.

## 5. Deploy it for free (so you have a live link to share)

1. Push this whole folder to a **public GitHub repo** (needs to include the `model/` folder
   with your trained `.keras` file and `class_names.json` — these are the trained weights,
   not just code)
2. Go to https://share.streamlit.io and sign in with GitHub
3. Click **"New app"**, select your repo, set the main file to `app.py`
4. Click **Deploy** — you'll get a public URL like `yourname-scene-classifier.streamlit.app`

That public URL is what goes on your resume/LinkedIn as your live project link.

---

## What to actually put on your resume once this is done

Once trained and deployed, a good, honest resume bullet looks like:

> "Built and deployed a natural scene image classifier (6 classes, ~25K images) using
> transfer learning with MobileNetV2, extending CNN concepts from Andrew Ng's Deep
> Learning Specialization. Deployed as a live web app via Streamlit Community Cloud."

**Be ready to explain in an interview:**
- Why transfer learning instead of training a CNN from scratch (less data needed, faster,
  leverages ImageNet's learned features)
- What fine-tuning does and why you only unfroze the top ~30 layers, not the whole base model
- What your test accuracy was, and one example the model got wrong (confusion matrix helps
  you find this — e.g. models often confuse "glacier" and "mountain" since they visually overlap)
- What you'd do differently with more time (more data, a different base model, better
  augmentation, deploying with a proper backend instead of Streamlit)

That last point matters most: a real interviewer will likely probe for genuine understanding,
not just that you followed a script — so spend time actually looking at your training curves
and confusion matrix before the interview, not just running the code once.
