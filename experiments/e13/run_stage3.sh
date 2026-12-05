#!/bin/bash
# E13 段 3: 腕 <腕> を 3 件ずつ 4 区切りで順に回す (各区切りは 110 分で切れる。続きから回る)。 使い方: run_stage3.sh <腕> <ポート>
H=$(cd "$(dirname "$0")" && pwd)
for ids in "23cf851_1 23cf851_2 23cf851_3" "396c5a2_1 396c5a2_2 396c5a2_3" "6bdbc26_1 6bdbc26_2 6bdbc26_3" "383cbac_1 383cbac_2 383cbac_3"; do
  echo "chunk $ids $(date -u +%H:%M)"; "$H/run_stage2.sh" "$1" "$2" "$ids"; done
echo ALLDONE
