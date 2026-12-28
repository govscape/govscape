import logging
import os
import shlex
import subprocess
import sys

from govscape.config import DataModel
from govscape.data_loader import build_data_loader

from .start_api_server import _get_arg_parser

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)


def download_indices(args):
    # Brings the local index files up to date with the remote ones before starting
    # the server. Files that are already there are only downloaded again if they
    # changed remotely, so restarts are quick when the local directory persists.
    # It can be called separately if you want to ensure the indices are downloaded
    # before starting the server.
    local_dm = DataModel(args.local_data_directory)
    remote_dm = DataModel(args.remote_data_directory)

    data_loader = build_data_loader(
        args.backend,
        args.bucket_name,
        local_base_dir=args.local_base_dir,
        profile_name=args.profile,
        endpoint_url=args.endpoint_url,
    )
    for remote_dir, local_dir in [
        (remote_dm.index_keyword_directory, local_dm.index_keyword_directory),
        (remote_dm.index_directory, local_dm.index_directory),
        (remote_dm.index_img_pg_directory, local_dm.index_img_pg_directory),
        (remote_dm.index_metadata_directory, local_dm.index_metadata_directory),
    ]:
        logging.info(f"Syncing indices from {remote_dir} to {local_dir}")
        data_loader.download_directory(remote_dir, local_dir)
        logging.info(f"Finished syncing indices from {remote_dir}")

    remote_blacklist = remote_dm.blacklist_file
    local_blacklist = local_dm.blacklist_file
    try:
        data_loader.download_file(remote_blacklist, local_blacklist)
        print(f"Downloaded blacklist: {remote_blacklist} -> {local_blacklist}")
    except Exception as e:
        print(f"No blacklist file to download ({e}); proceeding without one")


def main():
    if "--" in sys.argv:
        sep_index = sys.argv.index("--")
        app_argv = sys.argv[1:sep_index]
        gunicorn_argv = sys.argv[sep_index + 1 :]
    else:
        app_argv = sys.argv[1:]
        gunicorn_argv = [
            "gunicorn",
            "-c",
            "gunicorn.conf.py",
            "scripts.serving.start_api_server:create_app()",
        ]

    parser = _get_arg_parser()
    args = parser.parse_args(app_argv)
    download_indices(args)

    # Set APP_ARGS so create_app() can parse them without interfering with gunicorn argv
    os.environ["APP_ARGS"] = " ".join(shlex.quote(a) for a in app_argv)

    print("Running:", " ".join(gunicorn_argv))
    sys.exit(subprocess.call(gunicorn_argv))


if __name__ == "__main__":
    main()
