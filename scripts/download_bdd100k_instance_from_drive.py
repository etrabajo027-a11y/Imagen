#!/usr/bin/env python3
"""Download the official BDD100K instance-label ZIP from a shared Google Drive file.

The Drive file must be shared with the service-account email as Viewer.
"""
import argparse, hashlib, json, os, sys
from pathlib import Path
from zipfile import ZipFile
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

EXPECTED_MD5 = "651b41f229d7327d8c4af97772de4390"
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    raw = os.environ.get("GDRIVE_SERVICE_ACCOUNT_JSON", "")
    file_id = os.environ.get("GDRIVE_FILE_ID", "").strip()
    if not raw or not file_id:
        raise SystemExit("Faltan GDRIVE_SERVICE_ACCOUNT_JSON o GDRIVE_FILE_ID")
    info = json.loads(raw)
    credentials = service_account.Credentials.from_service_account_info(info, scopes=SCOPES)
    service = build("drive", "v3", credentials=credentials, cache_discovery=False)
    meta = service.files().get(fileId=file_id, fields="id,name,mimeType,size").execute()
    print(json.dumps({"drive_file_id": meta.get("id"), "name": meta.get("name"),
                      "mimeType": meta.get("mimeType"), "size": meta.get("size")}, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    request = service.files().get_media(fileId=file_id)
    with args.output.open("wb") as fh:
        downloader = MediaIoBaseDownload(fh, request, chunksize=8 * 1024 * 1024)
        done = False
        while not done:
            status, done = downloader.next_chunk()
            if status:
                print(f"Drive download: {status.progress() * 100:.1f}%", flush=True)
    digest = hashlib.md5(args.output.read_bytes()).hexdigest()
    if digest != EXPECTED_MD5:
        args.output.unlink(missing_ok=True)
        raise SystemExit(f"MD5 incorrecto: {digest}; esperado {EXPECTED_MD5}. Se eliminó el archivo.")
    with ZipFile(args.output) as z:
        bad = z.testzip()
        if bad:
            args.output.unlink(missing_ok=True)
            raise SystemExit(f"ZIP CRC incorrecto en {bad}")
        names = [n.replace("\\", "/").lower() for n in z.namelist()]
    has_train = any("labels/ins_seg/bitmasks/train/" in n for n in names)
    has_val = any("labels/ins_seg/bitmasks/val/" in n for n in names)
    if not (has_train and has_val):
        args.output.unlink(missing_ok=True)
        raise SystemExit("El ZIP no contiene bitmasks/ train y val de instance segmentation")
    print(json.dumps({"status":"PASS","md5":digest,"entries":len(names),
                      "train_bitmasks":has_train,"val_bitmasks":has_val}, indent=2))

if __name__ == "__main__":
    main()
