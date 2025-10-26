#!/bin/bash
#
source ~/.dartrc
$DART_HOME/bin/reech.exe -iteration ITERX -dimension $2 $2 -oversampling 1 -path $1 -projection
