import json
import os



REPO_ID = "AryanM2307/vitalvoice-parkinsons-ml"

FEATURE_NAMES = [
    "MDVP:Fo(Hz)",
    "MDVP:Fhi(Hz)",
    "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)",
    "MDVP:Jitter(Abs)",
    "MDVP:RAP",
    "MDVP:PPQ",
    "Jitter:DDP",
    "MDVP:Shimmer",
    "MDVP:Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "MDVP:APQ",
    "Shimmer:DDA",
    "NHR",
    "HNR",
    "RPDE",
    "DFA",
    "spread1",
    "spread2",
    "D2",
    "PPE",
]


class HFSVMModelLoader:

    def __init__(self):
        self.model = None
        self.schema = None
        self.metadata = None
        self.feature_names = FEATURE_NAMES

    def load(self):

        if self.model is not None:
            return

        import joblib
        from huggingface_hub import hf_hub_download
        token = os.getenv("HF_TOKEN")

        revision = os.getenv("HF_MODEL_REVISION", "")
        import re
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise RuntimeError("Set HF_MODEL_REVISION to a reviewed commit SHA.")

        repo_id = os.getenv("HF_REPO_ID", REPO_ID)

        model_path = hf_hub_download(
            repo_id=repo_id,
            filename="parkinsons_svm_pipeline.joblib",
            repo_type="model",
            token=token or False,
            revision=revision,
        )

        schema_path = hf_hub_download(
            repo_id=repo_id,
            filename="feature_schema.json",
            repo_type="model",
            token=token or False,
            revision=revision,
        )

        metadata_path = hf_hub_download(
            repo_id=repo_id,
            filename="model_metadata.json",
            repo_type="model",
            token=token or False,
            revision=revision,
        )

        with open(schema_path, "r", encoding="utf-8") as f:
            schema = json.load(f)

        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        # Validate feature schema
        if schema.get("input_feature_count") != len(FEATURE_NAMES):
            raise RuntimeError("Feature count mismatch in schema.")

        if schema.get("features") != FEATURE_NAMES:
            raise RuntimeError("Feature names or order mismatch in schema.")

        if schema.get("model_version") != metadata.get("model_version"):
            raise RuntimeError("Model version mismatch between schema and metadata.")

        if schema.get("score_type") != "decision_function":
            raise RuntimeError("Unexpected model score type.")

        model = joblib.load(model_path)

        if not hasattr(model, "predict"):
            raise RuntimeError("Invalid model artifact.")

        if not hasattr(model, "decision_function"):
            raise RuntimeError("Model does not support decision_function.")

        self.model = model
        self.schema = schema
        self.metadata = metadata

        print("Hugging Face model loaded successfully.")

    def is_loaded(self):
        return self.model is not None


# Shared model-loader instance
model_loader = HFSVMModelLoader()
