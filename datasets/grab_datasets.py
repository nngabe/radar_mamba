import gdown

url = "https://drive.google.com/drive/folders/1ftspBDBkz2s7aqCvOP81LBrywfOUEC1K"
gdown.download_folder(url, quiet=False, use_cookies=False)
