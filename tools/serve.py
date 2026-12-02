#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""零依赖静态服务器：python tools/serve.py

只为本地打开这个学习平台。默认 4173 端口，被占用就自动换下一个；
启动后会自动用默认浏览器打开。
"""
import functools
import http.server
import os
import socket
import threading
import webbrowser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def log_message(self, *args):
        pass


def free_port(start=4173, tries=20):
    for p in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(('127.0.0.1', p)) != 0:
                return p
    return start


def main():
    port = free_port()
    url = f'http://127.0.0.1:{port}/'
    handler = functools.partial(Handler, directory=ROOT)
    httpd = http.server.ThreadingHTTPServer(('127.0.0.1', port), handler)
    if not os.environ.get('NO_BROWSER'):
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    print(f'从零理解 AI 已启动：{url}', flush=True)
    print('关闭这个窗口（或按 Ctrl+C）即停止。', flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print('\n已停止。')


if __name__ == '__main__':
    main()
