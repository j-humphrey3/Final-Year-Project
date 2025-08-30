import os

SCREENSHOTS_DIR = "screenshots"
HTML_DIR = "html"
# no-no phrases for blocked websites
FILTER_KEYWORDS = [
    "verify you are human",
    "security of your connection",
    "review the security",
    "complete the action below",
    "ERR_NAME_NOT_RESOLVED",
    "cloudflare ray",
    "sucuri website firewall"
]

def contains_filter_phrase(html_path):
    try:
        with open(html_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read().lower()
            for phrase in FILTER_KEYWORDS:
                if phrase in content:
                    return True
    except Exception:
        return False
    return False
def filter_captcha_pairs(screenshots_dir=SCREENSHOTS_DIR, html_dir=HTML_DIR):
    html_files = [f for f in os.listdir(html_dir)]
    removed = 0

    for html_file in html_files:
        html_path = os.path.join(html_dir, html_file)
        if contains_filter_phrase(html_path):
            # delete screenshot/html pair if phrase found
            base = os.path.splitext(html_file)[0]
            screenshot_path = os.path.join(screenshots_dir, base + ".png")
            try:
                if os.path.exists(html_path):
                    os.remove(html_path)
                if os.path.exists(screenshot_path):
                    os.remove(screenshot_path)
                print(f"Removed pair for: {base}")
                removed += 1
            except Exception as e:
                print(f"Error removing pair for {base}: {e}")
    print(f"Removed {removed} captcha pairs.")

if __name__ == "__main__":
    filter_captcha_pairs()