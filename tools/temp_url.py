import urllib.request
import urllib.error

url = 'https://wikitext.sfo2.cdn.digitaloceanspaces.com/wikitext-103-raw-v1.zip'
req = urllib.request.Request(url, method='HEAD')
try:
    urllib.request.urlopen(req)
except urllib.error.HTTPError as e:
    if e.code == 301:
        print("Redirect Location:", e.headers['Location'])
    else:
        print(f"Error {e.code}")
