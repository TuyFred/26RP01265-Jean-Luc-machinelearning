# 26RP01265-Jean-Luc-machinelearning

One Streamlit testing site for both unsupervised projects.

1. **Project 1:** Isoko Customer Segmentation
2. **Project 2:** Water Service Area Clustering

- **Name:** `26RP01265-Jean-Luc-machinelearning`
- **Main file:** `app.py`
- **Local app:** http://localhost:8501
- **GitHub:** https://github.com/TuyFred/26RP01265-Jean-Luc-machinelearning

## How it works

The start page shows two project cards.  
You open one project and test the trained model.  
**Back** returns you to the cards so you can open the other project.  
Inside each project you see a green banner at the top: **This deployed model / Trained**.

## How to test

1. Open the app.
2. Choose a project card.
3. Change a record and click **Test this record**.
4. Use **Back** to choose the other project.

## Run locally

```bash
pip install -r requirements.txt
python scripts/train_models.py
streamlit run app.py
```
