import os
from PIL import Image, ImageStat
import re

SCREENSHOTS_DIR = "screenshots"
HTML_DIR = "html"

def is_blank_html(html_path, size_threshold=1024, text_length_threshold=100):
    #check file size and text length from file
    try:
        # check file size
        if os.path.getsize(html_path) < size_threshold:
            return True

        with open(html_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        #delete tags and whitespace
        text = re.sub(r'<[^>]+>', '', content).strip()
        #site is blank if source txt is short
        if len(text) < text_length_threshold:
            return True

        return False
    except Exception:
        return True

# AI was used to define "blank" detection heuristics using Pillow
def is_blank_screenshot(image_path, brightness_threshold=245, variance_threshold=10):
    #check avg brightness and variance in img
    try:
        with Image.open(image_path) as img:
            #image to grayscale
            gray = img.convert("L")
            stat = ImageStat.Stat(gray)
            mean = stat.mean[0]
            variance = stat.var[0]
            #if the image is very bright and has low variance its likely blank
            if mean > brightness_threshold and variance < variance_threshold:
                return True
        return False
    except Exception:
        return True

def cleanup_blank_pairs(screenshots_dir=SCREENSHOTS_DIR, html_dir=HTML_DIR):
    #for screenshot/source pair delete if blank
    screenshot_files = [f for f in os.listdir(screenshots_dir) if f.lower().endswith('.png')]
    html_files = [f for f in os.listdir(html_dir) if f.lower().endswith('.html')]

    # sets of base filenames
    screenshot_bases = set(os.path.splitext(f)[0] for f in screenshot_files)
    html_bases = set(os.path.splitext(f)[0] for f in html_files)

    #make sure we have just pairs
    matching_bases = screenshot_bases.intersection(html_bases)
    removed_count = 0

    for base in matching_bases:
        screenshot_path = os.path.join(screenshots_dir, base + ".png")
        html_path = os.path.join(html_dir, base + ".html")
        remove_pair = False

        # check HTML
        if is_blank_html(html_path):
            print(f"HTML file {html_path} considered blank.")
            remove_pair = True

        # check screenshot
        if is_blank_screenshot(screenshot_path):
            print(f"Screenshot {screenshot_path} considered blank.")
            remove_pair = True

        if remove_pair:
            try:
                os.remove(screenshot_path)
                os.remove(html_path)
                print(f"Deleted pair: {screenshot_path} and {html_path}")
                removed_count += 1
            except Exception as e:
                print(f"Error deleting pair {base}: {e}")

    print(f"Cleanup complete. Removed {removed_count} blank pairs.")

if __name__ == "__main__":
    cleanup_blank_pairs()