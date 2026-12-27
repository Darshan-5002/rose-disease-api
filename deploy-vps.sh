#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $EUID != 0 ]]; then
    echo "Run this script as root."
    exit 1
fi

app_dir=/opt/rose-disease-api
site=/etc/nginx/sites-available/rose-disease-api
apt-get update
apt-get install -y python3-venv nginx curl
if ! id rose-api >/dev/null 2>&1; then
    useradd --system --no-create-home --home-dir "$app_dir" --shell /usr/sbin/nologin rose-api
fi
install -d -o rose-api -g rose-api -m 750 "$app_dir"
install -m 644 app.py disease_advisor.py history_db.py leaf_segmentation.py rose_model.tflite requirements.txt "$app_dir/"
python3 -m venv "$app_dir/venv"
"$app_dir/venv/bin/python" -m pip install -r "$app_dir/requirements.txt"

cat > /etc/systemd/system/rose-api.service <<EOF
[Unit]
Description=Rose disease detection API
After=network.target

[Service]
User=rose-api
WorkingDirectory=$app_dir
ExecStart=$app_dir/venv/bin/gunicorn app:app --workers 1 --threads 1 --bind 127.0.0.1:5000 --timeout 120
Restart=on-failure
RestartSec=3
NoNewPrivileges=true
PrivateTmp=true

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable rose-api
systemctl restart rose-api
curl -fsS --retry 10 --retry-connrefused --retry-delay 2 http://127.0.0.1:5000/

cat > "$site" <<'EOF'
server {
    listen 80;
    server_name 162.35.54.246;
    client_max_body_size 15m;
    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 120s;
    }
}
EOF
ln -sfn "$site" /etc/nginx/sites-enabled/rose-disease-api
nginx -t
systemctl enable --now nginx
systemctl reload nginx
curl -fsS -H 'Host: 162.35.54.246' http://127.0.0.1/
echo "API ready at http://162.35.54.246/"
