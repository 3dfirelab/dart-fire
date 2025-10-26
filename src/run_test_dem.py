import subprocess

python_dart = '/home/paugam/DART581_1213/mypy/python/python3'
process = subprocess.Popen([python_dart, 'dart_tools_dao.py'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
output, error = process.communicate()

