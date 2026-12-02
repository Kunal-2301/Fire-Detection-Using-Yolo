import base64


def decodeImage(imgstring, fileName):
    imgdata = base64.b64decode(imgstring)
    with open(fileName, 'wb') as f:
        f.write(imgdata)


def encodeImage(jpeg_bytes):
    return base64.b64encode(jpeg_bytes).decode('utf-8')
