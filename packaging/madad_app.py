"""Entry point of the installed app."""
import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from brain.studio import main
    main()
