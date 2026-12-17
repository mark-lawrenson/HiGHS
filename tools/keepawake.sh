#!/bin/bash
# keepawake.sh MAX_MINUTES [DONE_FILE]   keep this orb awake while a job runs and no agent turn is active
# keepawake.sh gaps                      print every suspension the heartbeat saw
#
# An orb pauses 5 minutes after the agent's last work and 20 minutes after the last interaction, whichever is
# later. An authorized HTTP request to one of the thread's portals counts as an interaction
# (https://ampcode.com/docs/orbs/sizes-and-costs, "When an Orb Pauses"). Inside the orb the portal's name is in
# /etc/hosts and goes to a local proxy, which Amp never sees, so this sends the request to the public address.
#
# It stops pinging when DONE_FILE exists (default /tmp/keepawake/done) or after MAX_MINUTES of uptime, and the
# orb then pauses as usual. Run it as a service, which starts the command again when it exits:
#   amp orb service start keepawake --command '/path/to/keepawake.sh 480 /tmp/job.done'
# State and logs are in /tmp/keepawake. Remove that directory before another job.
set -u
dir=/tmp/keepawake
hb=$dir/heartbeat.log

now() { echo "$(date +%s) $(cut -d' ' -f1 /proc/uptime)"; }

if [ "${1:-}" = gaps ]; then
    # A suspension is a stretch where the wall clock moved and the uptime did not.
    awk 'NR > 1 && ($1 - w) - ($2 - u) > 15 {
             printf "suspended %d s, from %s UTC (uptime %.0f s)\n", ($1 - w) - ($2 - u), strftime("%F %T", w, 1), u; n++ }
         { w = $1; u = $2 }
         END { printf "%d suspension(s) in %d heartbeats\n", n, NR }' "$hb"
    exit 0
fi

max=${1:?usage: keepawake.sh MAX_MINUTES [DONE_FILE]}
done_file=${2:-$dir/done}
port=8765
mkdir -p $dir/www
echo ok >$dir/www/index.html
if [ -e $dir/finished ]; then sleep infinity; fi

python3 -m http.server $port --bind 127.0.0.1 --directory $dir/www >/dev/null 2>&1 &
(while :; do now >>$hb; sleep 5; done) &
sleep 2

url=$(amp orb portal $port --title 'Keep-awake ping' 2>/dev/null | grep -o 'https://[^ ]*' | tail -1)
host=${url#https://}
host=${host%%/*}
ip=
for doh in 'https://cloudflare-dns.com/dns-query' 'https://dns.google/resolve'; do
    ip=$(curl -s -m 10 "$doh?name=$host&type=A" -H 'accept: application/dns-json' |
        python3 -I -c 'import sys, json
a = [x["data"] for x in json.load(sys.stdin).get("Answer", []) if x.get("type") == 1]
print(a[-1] if a else "")' 2>/dev/null)
    [ -n "$ip" ] && break
done
echo "$(now) portal https://$host/ at ${ip:-unresolved}" >>$dir/ping.log
if [ -z "$host" ] || [ -z "$ip" ]; then
    echo "$(now) cannot ping: no portal or no public address" >>$dir/ping.log
    sleep infinity
fi

ping() { curl -s -o /dev/null -m 30 -b $dir/cookies -c $dir/cookies --resolve "$host:443:$ip" -w '%{http_code}' "https://$host/"; }

start=$(cut -d. -f1 /proc/uptime)
while [ ! -e "$done_file" ] && [ $(($(cut -d. -f1 /proc/uptime) - start)) -lt $((max * 60)) ]; do
    code=$(ping)
    if [ "$code" != 200 ]; then
        # Not signed in, or the session ran out: a login URL is good once and for a minute.
        login=$(amp portal login-url "https://$host/" 2>/dev/null)
        curl -s -o /dev/null -m 30 -L -b $dir/cookies -c $dir/cookies --resolve "$host:443:$ip" "$login"
        code="$code>$(ping)"
    fi
    echo "$(now) ping $code" >>$dir/ping.log
    sleep 240
done
echo "$(now) stopped pinging" >>$dir/ping.log
touch $dir/finished
sleep infinity
