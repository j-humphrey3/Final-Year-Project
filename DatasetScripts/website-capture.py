import asyncio
import csv
import os
import random
import signal
from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeoutError


CSV_FILE = "top-1m.csv"
TARGET_SUCCESSES = 10000
TIMEOUT_MS = 60000
WAIT_AFTER_LOAD_MS = 3000
MAX_WORKERS = 10

#output
SCREENSHOTS_DIR = "screenshots"
HTML_DIR = "html"

os.makedirs(SCREENSHOTS_DIR, exist_ok=True)
os.makedirs(HTML_DIR, exist_ok=True)

success_count = 0
failure_count = 0
lock = asyncio.Lock()
stop_event = asyncio.Event()


#process a single site func
async def process_site(context, rank, domain):
    # AI helped structure this async function for HTML and screenshot capture using Playwright
    #visits the site, capture 1920×1080 screen, saves source. return True if both files were successfully captured.
    safe_domain = domain.replace('.', '_')
    base_filename = f"{rank}_{safe_domain}"
    screenshot_path = os.path.join(SCREENSHOTS_DIR, base_filename + ".png")
    html_path = os.path.join(HTML_DIR, base_filename + ".html")
    urls_to_try = [f"https://{domain}", f"http://{domain}"] #<3 f strings

    for url in urls_to_try:
        page = None
        try:
            page = await context.new_page()
            await page.goto(url, wait_until="networkidle", timeout=TIMEOUT_MS)
            await page.wait_for_timeout(WAIT_AFTER_LOAD_MS)
            await page.screenshot(path=screenshot_path, full_page=False)

            html_content = await page.content()
            with open(html_path, "w", encoding="utf-8") as f:
                f.write(html_content)

            if (os.path.exists(screenshot_path) and os.path.getsize(screenshot_path) > 0 and
                    os.path.exists(html_path) and os.path.getsize(html_path) > 0):
                return True
        except PlaywrightTimeoutError:
            pass
        except Exception:
            pass
        finally:
            if page is not None:
                try:
                    await page.close()
                except Exception:
                    pass

    # if capture failed for both HTTPS and HTTP - remove any partial files
    for path in (screenshot_path, html_path):
        if os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass
    return False

# worker functionm
async def worker(queue, browser):
    # AI assisted with shared context logic using asyncio.Lock and stop_event to manage concurrency
    global success_count, failure_count
    context = await browser.new_context(viewport={"width": 1920, "height": 1080})

    while not stop_event.is_set():
        # check if hit desired success count
        async with lock:
            if success_count >= TARGET_SUCCESSES:
                break

        # get next website from queue
        try:
            website = await asyncio.wait_for(queue.get(), timeout=2)
        except asyncio.TimeoutError:
            break

        rank, domain = website
        # capture site
        result = await process_site(context, rank, domain)
        async with lock:
            if result:
                success_count += 1
            else:
                failure_count += 1
        queue.task_done()
    await context.close()


# main async func
async def main():
    global success_count, failure_count

    # load the csv
    websites = []
    with open(CSV_FILE, newline='', encoding='utf-8') as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            if len(row) >= 2:
                rank, domain = row[0].strip(), row[1].strip()
                if domain:
                    websites.append((rank, domain))
    if not websites:
        return

    random.shuffle(websites)
    queue = asyncio.Queue()
    for site in websites:
        await queue.put(site)

    # signal handlers for graceful shutdown
    #https://stackoverflow.com/questions/18499497/how-to-process-sigterm-signal-gracefully
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGINT, stop_event.set)
    loop.add_signal_handler(signal.SIGTERM, stop_event.set)

    # launch the browser + create worker tasks
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        tasks = [asyncio.create_task(worker(queue, browser)) for _ in range(MAX_WORKERS)]

        # Monitor until done or queue is empty
        while not stop_event.is_set():
            async with lock:
                if success_count >= TARGET_SUCCESSES:
                    break
            if queue.empty():
                break
            await asyncio.sleep(0.1)

        stop_event.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        await browser.close()

if __name__ == "__main__":
    try:
        asyncio.run(main()) #gogogogo
    except KeyboardInterrupt:
        pass
