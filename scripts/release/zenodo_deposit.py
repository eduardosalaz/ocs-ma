"""Zenodo deposit helper (REST API, no extra packages beyond `requests`).

Reads the token from the environment variable ZENODO_TOKEN (create one at
https://zenodo.org/account/settings/applications/ with scopes
deposit:write and deposit:actions; for a dry run use
https://sandbox.zenodo.org and --sandbox). Never pass the token on the
command line.

Typical flow:
  python scripts/release/zenodo_deposit.py create                  # new deposition, reserves a DOI, prints id + DOI
  python scripts/release/zenodo_deposit.py metadata <id>           # pushes .zenodo.json metadata to the deposition
  python scripts/release/zenodo_deposit.py upload <id> release/ocs-ma-v1.0.0.zip [more files]
  python scripts/release/zenodo_deposit.py show <id>               # lists files and state
  python scripts/release/zenodo_deposit.py publish <id>            # irreversible: mints the DOI
  python scripts/release/zenodo_deposit.py newversion <id>         # new version of a published record (v1.0.1)

The DOI reserved by `create` is the one to put into the manuscript's data
availability statement before uploading the final zip.
"""
from pathlib import Path
import argparse
import json
import os
import sys

import requests

ROOT = Path(__file__).resolve().parents[2]


def base(sandbox):
    return "https://sandbox.zenodo.org/api" if sandbox else "https://zenodo.org/api"


def token():
    t = os.environ.get("ZENODO_TOKEN")
    if not t:
        sys.exit("set ZENODO_TOKEN in the environment first (not on the command line)")
    return t


def req(method, url, sandbox, **kw):
    params = kw.pop("params", {})
    params["access_token"] = token()
    r = requests.request(method, url, params=params, **kw)
    if r.status_code >= 400:
        sys.exit(f"{method} {url} -> {r.status_code}: {r.text[:800]}")
    return r.json() if r.text else {}


def load_metadata():
    z = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    # the deposit API wants a subset of the .zenodo.json fields under "metadata"
    md = {k: z[k] for k in ("title", "upload_type", "description", "creators", "license",
                           "keywords", "version", "language", "notes", "related_identifiers") if k in z}
    md.setdefault("access_right", "open")
    return {"metadata": md}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["create", "metadata", "upload", "show", "publish", "newversion"])
    ap.add_argument("dep_id", nargs="?")
    ap.add_argument("files", nargs="*")
    ap.add_argument("--sandbox", action="store_true")
    a = ap.parse_args()
    B = base(a.sandbox)

    if a.action == "create":
        d = req("POST", f"{B}/deposit/depositions", a.sandbox, json={"metadata": {**load_metadata()["metadata"],
                                                                                 "prereserve_doi": True}})
        doi = d.get("metadata", {}).get("prereserve_doi", {}).get("doi")
        print(f"deposition id: {d['id']}\nreserved DOI: {doi}\nedit URL: {d['links'].get('html')}")
        return
    if not a.dep_id:
        sys.exit("deposition id required")
    if a.action == "metadata":
        d = req("PUT", f"{B}/deposit/depositions/{a.dep_id}", a.sandbox, json=load_metadata())
        print("metadata updated:", d["metadata"]["title"])
    elif a.action == "upload":
        d = req("GET", f"{B}/deposit/depositions/{a.dep_id}", a.sandbox)
        bucket = d["links"]["bucket"]
        for f in a.files:
            p = Path(f)
            with open(p, "rb") as fh:
                r = requests.put(f"{bucket}/{p.name}", data=fh, params={"access_token": token()})
            if r.status_code >= 400:
                sys.exit(f"upload {p.name} -> {r.status_code}: {r.text[:400]}")
            print(f"uploaded {p.name} ({p.stat().st_size/1e6:.1f} MB) checksum {r.json().get('checksum')}")
    elif a.action == "show":
        d = req("GET", f"{B}/deposit/depositions/{a.dep_id}", a.sandbox)
        print(json.dumps({"id": d["id"], "state": d.get("state"), "submitted": d.get("submitted"),
                          "doi": d.get("doi") or d.get("metadata", {}).get("prereserve_doi", {}).get("doi"),
                          "files": [(x["filename"], x["filesize"]) for x in d.get("files", [])]}, indent=2))
    elif a.action == "publish":
        print("publishing is irreversible; type the deposition id again to confirm: ", end="", flush=True)
        if sys.stdin.readline().strip() != str(a.dep_id):
            sys.exit("aborted")
        d = req("POST", f"{B}/deposit/depositions/{a.dep_id}/actions/publish", a.sandbox)
        print("published:", d.get("doi_url") or d.get("doi"))
    elif a.action == "newversion":
        d = req("POST", f"{B}/deposit/depositions/{a.dep_id}/actions/newversion", a.sandbox)
        new = d["links"]["latest_draft"].rstrip("/").split("/")[-1]
        print("new draft deposition id:", new, "(update metadata/version, replace files, then publish)")


if __name__ == "__main__":
    main()
