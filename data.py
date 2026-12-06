import os
from contextlib import closing
from urllib.parse import urlparse

import boto3
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config


DEFAULT_URI = (
    "s3://sagemaker-example-files-prod-us-east-1/"
    "datasets/tabular/uci_abalone/abalone.csv"
)
NUM_COLS = [
    "length", "diameter", "height", "whole_weight",
    "shucked_weight", "viscera_weight", "shell_weight",
]
COLS = ["sex", *NUM_COLS, "rings"]


def load_data():
    uri = os.getenv("S3_URI") or DEFAULT_URI
    parts = urlparse(uri)
    key = parts.path.lstrip("/")
    if parts.scheme != "s3" or not parts.netloc or not key:
        raise ValueError("Укажите S3_URI в формате s3://bucket/key")

    endpoint = os.getenv("S3_ENDPOINT_URL") or None
    unsigned = os.getenv("S3_UNSIGNED", "1") == "1"
    client = boto3.client(
        "s3",
        region_name=os.getenv("AWS_DEFAULT_REGION") or "us-east-1",
        endpoint_url=endpoint,
        config=Config(
            signature_version=UNSIGNED if unsigned else "s3v4",
            s3={"addressing_style": "path"} if endpoint else None,
            connect_timeout=10,
            read_timeout=30,
        ),
    )

    obj = client.get_object(Bucket=parts.netloc, Key=key)
    with closing(obj["Body"]) as body:
        df = pd.read_csv(body, header=None, names=COLS)
    return df
