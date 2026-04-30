# s3_utils.py
import os
import boto3
from botocore.exceptions import ClientError

def s3_client():
    # boto3 will take credentials from env or IAM role
    # S3 Express One Zone buckets require region to be specified
    region = os.environ.get("AWS_REGION", "ap-south-1")
    return boto3.client("s3", region_name=region)

def list_objects(bucket: str, prefix: str = ""):
    try:
        s3 = s3_client()
        paginator = s3.get_paginator("list_objects_v2")
        out = []
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            if "Contents" in page:
                for obj in page["Contents"]:
                    out.append({"key": obj["Key"], "size": obj["Size"], "last_modified": obj["LastModified"].isoformat()})
        return out
    except ClientError as e:
        error_code = e.response.get("Error", {}).get("Code", "Unknown")
        error_msg = e.response.get("Error", {}).get("Message", str(e))
        # S3 Express buckets require CreateSession permission
        if "CreateSession" in error_msg or "AccessDenied" in error_code:
            raise Exception(f"AWS S3 Access Denied: Your credentials need 's3express:CreateSession' permission for S3 Express buckets. Error: {error_msg}")
        raise Exception(f"AWS S3 Error ({error_code}): {error_msg}")
    except Exception as e:
        raise Exception(f"S3 list error: {str(e)}")

def download_file(bucket: str, key: str, local_path: str):
    s3 = s3_client()
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    try:
        s3.download_file(bucket, key, local_path)
    except ClientError as e:
        raise

    return local_path
