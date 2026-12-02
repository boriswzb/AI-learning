# 从零理解 AI · 交互式学习平台
# 纯静态站点：镜像里只有 index.html + assets/，nginx 直接托管。
FROM nginx:alpine

COPY index.html /usr/share/nginx/html/index.html
COPY assets/ /usr/share/nginx/html/assets/

# 站点不需要任何后端；开启 gzip 让 JS 传得更小
RUN printf 'gzip on;\ngzip_types text/css application/javascript application/json image/svg+xml;\ngzip_min_length 1024;\n' \
    > /etc/nginx/conf.d/gzip.conf

EXPOSE 80
