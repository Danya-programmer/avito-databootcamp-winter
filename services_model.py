"""Fit the expanded context pipeline exclusively on Services chats."""
import sys
import candidates


def main(source):
    candidates.main(source, expanded=True, vertical='Services')


if __name__ == '__main__':
    main(sys.argv[1])
