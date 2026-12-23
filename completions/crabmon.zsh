#compdef crabmon

_crabmon() {
    _arguments -s \
        '(-r --refresh)'{-r,--refresh}'[refresh interval in ms]:milliseconds:' \
        '(-s --sort)'{-s,--sort}'[sort column]:key:(pid name cpu mem virt disk time user state threads nice fds pss growth majflt swap net wait iowait gpu gpumem)' \
        '(-g --group)'{-g,--group}'[group processes]:by:(none service container user)' \
        '--record[write every sample to a JSONL recording, replacing the file]:file:_files' \
        '--record-rotate[keep a rotating recording in a directory]:directory:_files -/' \
        '--replay[replay a recording instead of sampling]:file:_files' \
        '--remote[monitor another host over SSH]:target:_hosts' \
        '--remote-command[command to run on the remote host]:command:' \
        '*--ssh-option[pass -o OPT to ssh for --remote]:option:' \
        '--serve[serve Prometheus metrics on ADDR]:address:' \
        '--stream[print one JSON snapshot per line forever]' \
        '--feed[stream to another crabmon that asks for what it needs]' \
        '--alerts[with --serve/--stream: evaluate alert rules headlessly]' \
        '--columns[process-table columns, comma separated]:columns:' \
        '--diff[compare two snapshots, or one recording end to end]:file:_files' \
        '--report[write a recording as a self-contained HTML report]:file:_files' \
        '--test-rules[say when each alert rule would have fired in a recording]:file:_files' \
        '--from[read a recording from this time (UTC), or the last 2h of it]:time:' \
        '--to[read a recording up to this time (UTC)]:time:' \
        '--doctor[report what this host lets crabmon measure, and exit]' \
        '--annotate[note TEXT on the timeline of every crabmon sampling this host]:text:' \
        '--events[print the events timeline, kept across restarts]' \
        '--since[with --events: only the last AGE of it, e.g. 2h]:age:' \
        '--profile[sample what PID spends its CPU time on]:pid:_pids' \
        '--stacks[with --profile: who called what]:form:(tree folded)' \
        '--watch[block until processes match QUERY, then exit 1]:query:' \
        '--watch-rule[block until a metric condition holds, e.g. cpu>=90]:rule:' \
        '--watch-for[require the match to hold this many seconds]:seconds:' \
        '--watch-timeout[give up after this many seconds; 0 waits forever]:seconds:' \
        '(-a --ascending)'{-a,--ascending}'[sort ascending]' \
        '(-d --descending)'{-d,--descending}'[sort descending (the default)]' \
        '(-f --filter)'{-f,--filter}'[initial process filter]:query:' \
        '(-t --tree)'{-t,--tree}'[start in tree view]' \
        '(-l --layout)'{-l,--layout}'[initial layout]:layout:(dashboard processes cpu io fleet)' \
        '--theme[colour theme]:theme:(default mono nord solarized gruvbox)' \
        '--no-color[disable colour]' \
        '--no-mouse[do not capture mouse events]' \
        '(-1 --once)'{-1,--once}'[print one snapshot and exit]' \
        '--format[output format for --once, --watch, --diff and --doctor]:format:(json csv text)' \
        '(-n --top)'{-n,--top}'[limit --once output to N processes]:count:' \
        '(-c --config)'{-c,--config}'[alternate config file]:file:_files' \
        '(-h --help)'{-h,--help}'[show help]' \
        '(-V --version)'{-V,--version}'[show version]'
}

_crabmon "$@"
