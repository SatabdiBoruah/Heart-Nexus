# Heart Nexus / GoodHealth

Heart Nexus is a Streamlit dashboard for heart-risk simulation and explainable clinical reporting. It loads a trained model and scaler from local pickle files, lets you adjust patient-like inputs from the sidebar, and generates a PDF clinical blueprint from the current risk profile.

## What it does

- Calculates a vascular risk score from the selected inputs
- Presents a live gauge, narrative summary, and explainability view
- Generates a downloadable PDF report with the current simulation output
- Supports a dark/light UI theme through Streamlit session state and custom CSS

## Repository layout

- `app.py` - Streamlit application entrypoint
- `styles.css` - Custom styling used by the app
- `heart_model.pkl` - Saved risk model used for inference
- `scaler.pkl` - Saved feature scaler used before prediction
- `img1.png`, `img2.png`, `img3.png` - Supporting assets
- `heart-nexus/` - Bundled local virtual environment; not needed for source control

## Prerequisites

- Python 3.11 or newer
- A working `pip`
- The model artifacts in the repository root:
  - `heart_model.pkl`
  - `scaler.pkl`
  - `styles.css`
- `scikit-learn==1.6.1` is pinned because the bundled model artifacts were serialized with that version.

## Installation

Create and activate a virtual environment, then install the project dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If you are using the bundled `heart-nexus` environment, activate that environment instead of creating `.venv`.

## Run the app

Start the Streamlit app from the repository root:

```bash
streamlit run app.py
```

The app will load the model and scaler from the same directory as `app.py`.

## Notes

- The app expects the pickle files to remain alongside `app.py`.
- The generated PDF is created in memory and downloaded through Streamlit; it is not written to disk by default.
- If the model files are missing, the app stops early and shows a startup error.
