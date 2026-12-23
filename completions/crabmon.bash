# bash completion for crabmon
_crabmon() {
    local cur prev opts
    COMPREPLY=()
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    opts="-r --refresh -s --sort -a --ascending -d --descending -f --filter
          -t --tree -l --layout --theme --no-color --no-mouse -1 --once --format
          -n --top -c --config -g --group --columns --record --record-rotate
          --replay --remote
          --remote-command --ssh-option --serve --stream --feed --alerts --diff --report --test-rules --from --to --doctor --annotate --events --since --profile --stacks --watch --watch-rule
          --watch-for --watch-timeout -h --help -V --version"

    case "$prev" in
        -s|--sort)
            COMPREPLY=($(compgen -W "pid name cpu mem virt disk time user state threads nice fds pss growth majflt swap net wait iowait gpu gpumem" -- "$cur"))
            return 0 ;;
        -g|--group)
            COMPREPLY=($(compgen -W "none service container user" -- "$cur"))
            return 0 ;;
        --columns)
            COMPREPLY=($(compgen -W "mark pid user state cpu trend wait iowait gpu gpumem mem pss swap growth majflt net virt thr ni fd disk time ports name" -- "$cur"))
            return 0 ;;
        --record|--replay|--diff|--report|--test-rules)
            COMPREPLY=($(compgen -f -- "$cur"))
            return 0 ;;
        --record-rotate)
            COMPREPLY=($(compgen -d -- "$cur"))
            return 0 ;;
        --stacks)
            COMPREPLY=($(compgen -W "tree folded" -- "$cur"))
            return 0 ;;
        --profile)
            COMPREPLY=($(compgen -W "$(ps -eo pid= 2>/dev/null)" -- "$cur"))
            return 0 ;;
        --since|--from|--to|--watch|--watch-rule|--watch-for|--watch-timeout)
            return 0 ;;
        --remote|--remote-command|--ssh-option|--serve)
            return 0 ;;
        -l|--layout)
            COMPREPLY=($(compgen -W "dashboard processes cpu io fleet" -- "$cur"))
            return 0 ;;
        --theme)
            COMPREPLY=($(compgen -W "default mono nord solarized gruvbox" -- "$cur"))
            return 0 ;;
        --format)
            COMPREPLY=($(compgen -W "json csv text" -- "$cur"))
            return 0 ;;
        -c|--config)
            COMPREPLY=($(compgen -f -- "$cur"))
            return 0 ;;
        -r|--refresh|-n|--top|-f|--filter)
            return 0 ;;
    esac

    COMPREPLY=($(compgen -W "$opts" -- "$cur"))
}
complete -F _crabmon crabmon
