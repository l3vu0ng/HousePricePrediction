#!/bin/bash
set -euo pipefail

PYTHON=/home/ec2-user/anaconda3/envs/JupyterSystemEnv/bin/python
SCRIPT_DIR=/opt/sagemaker-autostop
SCRIPT="$SCRIPT_DIR/autostop.py"
URL=https://raw.githubusercontent.com/aws-samples/amazon-sagemaker-notebook-instance-lifecycle-config-samples/master/scripts/auto-stop-idle/autostop.py

echo "Checking Python dependencies"
"$PYTHON" -c 'import boto3, requests'

echo "Downloading autostop.py"
install -d -m 0755 "$SCRIPT_DIR"
timeout 30s wget --timeout=10 --tries=2 -O "$SCRIPT.tmp" "$URL"
mv "$SCRIPT.tmp" "$SCRIPT"

echo "Starting cron"
systemctl start crond
systemctl is-active crond

echo "Installing the idle checker"
cat > /etc/cron.d/sagemaker-autostop <<EOF
*/5 * * * * root $PYTHON $SCRIPT --time 3600 --ignore-connections >> /var/log/sagemaker-autostop.log 2>&1
EOF
chmod 0644 /etc/cron.d/sagemaker-autostop

echo "AUTOSTOP_CONFIGURED"