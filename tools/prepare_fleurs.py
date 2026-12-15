"""Stage the pinned public test archive prefixes in a private empty directory."""
import hashlib
from pathlib import Path
import tarfile

CHECKS = {
    "cmn_hans_cn": ("5ef45c4716b52289b5a80158fc2d43ff9735a66cf9fd30b52f8c8de94bb7b7f9",
                    "5734461648f816181d7dab5fc79204b18c4b9bc2cd5138225b25c72d18385d21"),
    "en_us": ("b2afa66ee79aadb89a4a28db10a8fcf8120675f100afa541c73a88acc27d7be2",
              "74c046239374deeb60fa63f258f907388093a32bcaa3140965f70ef05c79f7ca"),
}


def stage(lang, code):
    for ext, sha in zip(("gz", "tsv"), CHECKS[code]):
        if hashlib.sha256(Path(code+"."+ext).read_bytes()).hexdigest() != sha:
            raise ValueError("wrong FLEURS prefix or reference")
    with open(code+".tsv", encoding="utf-8") as f:
        refs = {row.split("\t")[1]: row.split("\t")[2] for row in f}
    with tarfile.open(code+".gz", "r|gz") as archive, open(lang+".lst", "x", encoding="utf-8") as out:
        i = 0
        for member in archive:
            if member.isfile() and member.name[5:] in refs:
                name = lang + str(i)
                with open(name+".wav", "xb") as wav:
                    wav.write(archive.extractfile(member).read())
                ref = refs[member.name[5:]]
                print("|".join([name, ref, name+".wav", ref]), file=out)
                i += 1
                if i == 8:
                    return
        raise ValueError("too few samples")


if __name__ == "__main__":
    stage("zh", "cmn_hans_cn")
    stage("en", "en_us")
