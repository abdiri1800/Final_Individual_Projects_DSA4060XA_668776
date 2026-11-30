#!/usr/bin/env bash
# Download the public Meetup EBSN dataset into data/raw/.
set -euo pipefail
mkdir -p data/raw
cd data/raw
if [ ! -d meetup_dataset ]; then
  git clone --depth 1 https://github.com/wuyuehit/meetup_dataset.git
fi
find meetup_dataset -type f \( -name 'user_event*.zip' -o -name 'event_group*.zip' -o -name 'user_group.csv' \) -exec cp {} . \;
echo "Downloaded files:"
ls -lh
echo "Required: user_event-0.csv.zip, user_event-1.zip, event_group.csv.zip."
