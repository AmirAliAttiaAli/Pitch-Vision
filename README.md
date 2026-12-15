# ⚽ Pitch Vision — Smart Football Match Analytics

End-to-end football broadcast analysis and player intelligence platform combining:

- **Player, Ball & Team Detection + Tracking** (YOLOv11 + BoT-SORT + GMM jersey clustering)
- **Live Possession & Interactive 2D Tactical Pitch** (32-keypoint pitch homography, occupancy heatmap & team shapes)
- **Passing Networks & Visual Offside Checks** (pass logs, offside snapshots with camera uncertainty bands)
- **Automated Tactical Match Reports** (defensive shape, pressing & territory insights)
- **Match Squad Outlook & 30-Day Injury Risk** (XGBoost performance & fitness forecasting with SHAP explainability)

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
