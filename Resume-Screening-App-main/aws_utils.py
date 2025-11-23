# aws_utils.py
import os
import boto3
from botocore.exceptions import BotoCoreError, ClientError

def get_s3_client():
    """
    Returns an S3 client using environment/instance credentials or IAM role.
    Make sure AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, and AWS_REGION (optional) are set if using keys.
    """
    return boto3.client("s3")

def upload_file_to_s3(local_path: str, bucket_name: str, s3_key: str) -> bool:
    """
    Upload local file to S3.
    Returns True on success, False on failure.
    """
    s3 = get_s3_client()
    try:
        s3.upload_file(local_path, bucket_name, s3_key)
        return True
    except (BotoCoreError, ClientError) as e:
        print("S3 upload error:", e)
        return False
