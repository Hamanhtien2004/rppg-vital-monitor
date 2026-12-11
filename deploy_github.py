"""Tự động tạo repository GitHub, đẩy mã nguồn và kích hoạt tên miền GitHub Pages cho tài khoản Git hiện tại."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.request


def get_git_credential(interactive: bool = True):
    env = os.environ.copy()
    if not interactive:
        env["GCM_INTERACTIVE"] = "never"
        env["GIT_TERMINAL_PROMPT"] = "0"
    proc = subprocess.run(
        ["git", "credential", "fill"],
        input="protocol=https\nhost=github.com\n\n",
        text=True,
        capture_output=True,
        env=env,
        timeout=60 if interactive else 8,
    )
    if proc.returncode != 0:
        return None, None
    creds = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            creds[k.strip()] = v.strip()
    return creds.get("username"), creds.get("password")


def github_api(method: str, path: str, token: str, payload=None):
    url = f"https://api.github.com{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "rppg-vital-monitor-deployer",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, (json.loads(body) if body else {})
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(err_body)
        except Exception:
            parsed = {"message": err_body}
        return e.code, parsed


def main() -> int:
    parser = argparse.ArgumentParser(description="Deploy rPPG Vital Monitor to GitHub Pages")
    parser.add_argument("--repo", default="rppg-vital-monitor", help="Target GitHub repository name")
    parser.add_argument("--non-interactive", action="store_true", help="Do not open interactive login dialog")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    os.chdir(repo_root)

    username, token = get_git_credential(interactive=not args.non_interactive)
    if not token:
        print("[WARN] Chưa tìm thấy phiên đăng nhập GitHub trong Windows Credential Manager.")
        print("       Hãy bấm nút ▶ trên tệp deploy_github.py để cửa sổ đăng nhập GitHub hiện lên và tự động xuất bản.")
        return 2

    status_me, me = github_api("GET", "/user", token)
    if status_me != 200:
        print(f"[ERROR] Xác thực GitHub thất bại (HTTP {status_me}): {me.get('message')}")
        return 1

    owner = me.get("login") or username
    repo_name = args.repo
    print(f"[OK] Đã xác thực tài khoản GitHub: {owner}")

    status_repo, _ = github_api("GET", f"/repos/{owner}/{repo_name}", token)
    if status_repo == 404:
        print(f"[INFO] Đang khởi tạo repository công khai: {owner}/{repo_name} ...")
        st_create, created = github_api(
            "POST",
            "/user/repos",
            token,
            {
                "name": repo_name,
                "description": "Contactless rPPG Real-Time Heart Rate (BPM) & Oxygen Saturation (SpO2) Monitor Web App & Python Desktop",
                "private": False,
                "has_issues": True,
            },
        )
        if st_create not in (200, 201):
            print(f"[ERROR] Không thể tạo repository (HTTP {st_create}): {created.get('message')}")
            return 1
    else:
        print(f"[OK] Repository đã tồn tại: https://github.com/{owner}/{repo_name}")

    remote_url = f"https://github.com/{owner}/{repo_name}.git"
    remotes = subprocess.run(["git", "remote"], text=True, capture_output=True).stdout.split()
    if "origin" in remotes:
        subprocess.run(["git", "remote", "set-url", "origin", remote_url], check=True)
    else:
        subprocess.run(["git", "remote", "add", "origin", remote_url], check=True)

    # Auto-stage and commit any working tree updates before pushing
    status_out = subprocess.run(["git", "status", "--porcelain"], text=True, capture_output=True).stdout.strip()
    if status_out:
        print("[INFO] Phát hiện thay đổi mới trong thư mục dự án — đang đóng gói commit mới nhất ...")
        subprocess.run(["git", "add", "-A"], check=True)
        subprocess.run(
            ["git", "commit", "-m", "chore: sync latest rPPG BPM & SpO2 app updates to GitHub Pages"],
            check=True,
        )

    print(f"[INFO] Đang đẩy mã nguồn mới nhất lên {remote_url} ...")
    subprocess.run(["git", "push", "-u", "origin", "main"], check=True)

    # Enable GitHub Pages from main:/docs (works immediately even without waiting for Actions permissions)
    st_pages, pages_info = github_api("GET", f"/repos/{owner}/{repo_name}/pages", token)
    if st_pages == 404:
        print("[INFO] Đang kích hoạt tên miền GitHub Pages (/docs trên nhánh main) ...")
        st_enable, en_res = github_api(
            "POST",
            f"/repos/{owner}/{repo_name}/pages",
            token,
            {"source": {"branch": "main", "path": "/docs"}},
        )
        if st_enable in (200, 201, 202):
            pages_info = en_res
        else:
            print(f"[WARN] Không thể tự bật Pages qua API (HTTP {st_enable}): {en_res.get('message')}")

    # Also check if user has a custom domain on their <owner>.github.io user site
    st_user_pages, user_pages = github_api("GET", f"/repos/{owner}/{owner}.github.io/pages", token)
    custom_cname = user_pages.get("cname") if st_user_pages == 200 else None

    live_url = pages_info.get("html_url") or (
        f"https://{custom_cname}/{repo_name}/" if custom_cname else f"https://{owner.lower()}.github.io/{repo_name}/"
    )
    # Attach live GitHub Pages URL directly to repository About homepage
    github_api("PATCH", f"/repos/{owner}/{repo_name}", token, {"homepage": live_url})
    print("\n============================================================")
    print(f"[SUCCESS] ĐÃ XUẤT BẢN ỨNG DỤNG LÊN TÊN MIỀN GITHUB CỦA BẠN!")
    print(f"  Repository : https://github.com/{owner}/{repo_name}")
    print(f"  Tên miền   : {live_url}")
    print("  (GitHub Pages mất khoảng 30–60 giây để cấp chứng chỉ HTTPS lần đầu)")
    print("============================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
