#!/bin/sh
set -eu
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$PROJECT_DIR"
if [ -n "${MICRODUCK_PYTHON:-}" ]; then
  LAB_PYTHON="$MICRODUCK_PYTHON"
elif [ -x "$PROJECT_DIR/.venv/bin/python" ]; then
  LAB_PYTHON="$PROJECT_DIR/.venv/bin/python"
else
  LAB_PYTHON=python3
fi
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
if [ "$#" -gt 0 ]; then
  exec "$LAB_PYTHON" -m microduck_lab.cli connect "$@"
fi
printf 'MicroDuck GPU连接向导（只检查/安装，不启动训练）\n'
printf 'SSH别名或user@host（需已配置密钥登录）: '
read -r LAB_HOST
printf '已有篮球任务根目录；留空表示安装到新的独立目录: '
read -r LAB_ROOT
if [ -n "$LAB_ROOT" ]; then
  exec "$LAB_PYTHON" -m microduck_lab.cli connect --host "$LAB_HOST" --root "$LAB_ROOT"
fi
printf '新环境会下载模型和数GB依赖，不修改已有Python环境。\n'
printf '本地资产缓存目录（含source.tar.gz和checkpoint.pt）；直接回车由服务器下载: '
read -r LAB_CACHE
if [ -n "$LAB_CACHE" ]; then
  exec "$LAB_PYTHON" -m microduck_lab.cli connect --host "$LAB_HOST" --bootstrap --asset-cache "$LAB_CACHE"
else
  exec "$LAB_PYTHON" -m microduck_lab.cli connect --host "$LAB_HOST" --bootstrap
fi
