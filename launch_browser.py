import time
import webbrowser
import urllib.request

url = "http://127.0.0.1:8000"

# Wait until the local server is ready
for attempt in range(300):
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            if response.status == 200:
                webbrowser.open(url)
                break
    except OSError:
        time.sleep(1)
else:
    print("Server did not become ready. Check the server window.")