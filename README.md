# Bilingual Melanoma Screening Demo

A Streamlit portfolio application that estimates melanoma risk from a user-supplied skin-lesion image and can display a Grad-CAM visualization. The interface supports Turkish and English; Turkish is the default.

## Important medical notice

This project is an educational screening demonstration, not a medical device or a substitute for diagnosis. Its output may be incorrect. Do not use it to make treatment decisions. Consult a qualified dermatologist about any concerning lesion or health question.

## Privacy

Uploaded images are processed by the running Streamlit instance. This application does not intentionally save or transmit them. A public deployment may still expose uploads to the infrastructure operator and its logs or monitoring systems. Do not upload identifiable or sensitive medical images unless you trust the deployment and understand its privacy policy.

## Features

- Turkish and English interface
- JPG and PNG uploads
- Melanoma and benign probability display
- Configurable classification threshold
- Optional Grad-CAM overlay and raw heatmap
- Downloadable local debug information

## Local setup

Python 3.9 is recommended for the currently pinned TensorFlow release.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open the local address printed by Streamlit, normally `http://localhost:8501`.

## Model files

The application expects these artifacts beside `streamlit_app.py`:

- `best_model_infer_savedmodel/` for inference
- `best_model_infer.keras` for Grad-CAM

They are deliberately ignored by Git because model provenance, licensing, redistribution rights, size limits, model-card documentation, and release hosting must be resolved before public publication. Keep them local by default. For deployment, supply equivalent artifacts separately or set:

- `INFER_SAVEDMODEL_DIR`
- `KERAS_MODEL_PATH`

Optional runtime settings are `DEFAULT_THRESHOLD` (default `0.35`) and `MELANOMA_INDEX` (default `1`).

## Known limitations

- Results depend on the supplied model and image quality.
- Performance has not been established for clinical use or across populations, devices, and capture conditions.
- Grad-CAM is an explanatory visualization, not evidence of diagnostic correctness.
- The default debug panel may display local runtime paths and version details; disable it before exposing a public deployment if those details are not appropriate to share.

## Publication checklist

Before making this project public:

1. Document the model's source, training data, evaluation, intended use, limitations, and license in a model card.
2. Confirm that neither model weights nor training data contain or disclose restricted or personal data.
3. Choose approved model hosting or release storage and document how deployments obtain the artifacts.
4. Add an appropriate source-code license and deployment-specific privacy notice.
5. Run a security and privacy review of the intended hosting environment.

## License

The source code is available under the [MIT License](LICENSE). Model artifacts and datasets are not covered by this source-code license unless their respective owners explicitly state otherwise.
