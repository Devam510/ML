import requests

url = "https://integrate.api.nvidia.com/v1/chat/completions"
headers = {
    "Authorization": "Bearer YOUR_NVIDIA_NIM_API_KEY_HERE",
    "Content-Type": "application/json"
}
payload = {
    "model": "meta/llama-3.2-11b-vision-instruct",
    "messages": [{"role": "user", "content": "hello"}]
}

resp = requests.post(url, headers=headers, json=payload)
print(resp.status_code)
print(resp.text)
