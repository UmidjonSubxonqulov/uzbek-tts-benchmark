# Copied from jik876/hifi-gan (MIT License, Copyright (c) 2020 Jungil Kong; see LICENSE in this directory),
# file `env.py` at commit 4769534d45265d52a904b850da5a622601885777,
# source sha256 f5212e8402468ba2b68f79fac906ae48b0762625db368232bbff3bc31fa2b42b. Unchanged apart from this header.
import os
import shutil


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self


def build_env(config, config_name, path):
    t_path = os.path.join(path, config_name)
    if config != t_path:
        os.makedirs(path, exist_ok=True)
        shutil.copyfile(config, os.path.join(path, config_name))
