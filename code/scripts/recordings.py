"""Compatibility for published D2.6–D3.5 recordings after shared code changed."""

from hashlib import sha256
import json

# Verified against the published recordings. Pin each recording and the
# compatible reader's source hash. New runs must use their actual source.
READERS = {
    "d26": "56ff40ab0a5a80756b65ca0b1702548376bbc8ee52cf3a984195d5c06207a5ef",
    "d27": "f92caa4ec94e358e461678f1ed94e583c5df81af4fde33d91b76bce567839164",
    "d28": "0badb245345b4ca6c0b3a3cae0ec69e397a52e1b3bb7ef9c2e3da51dd6808259",
    "d29": "59d67283508383b7c2d450912a8123174a2d4e9c580dcf8826f4cdd4cc314066",
    "d30": "b238c15f3d51ed7c4040f5ccbc4d167afd6a74b36e4fe839fa9569ce82f41776",
    "d31": "61f8f342268e6a5da68d7802038c5b19e79897e61567d92aad3cb6bafd5ddd2f",
    "d32": "8fdf69927a6b39f2dae8e3d5f93a1951646d673fc2113362a12e6df1848cb064",
    "d33": "bfc437519a2799fb8e009f7e6db8ff4a7186b31380bae3cf2b4a520e00bce19f",
    "d34": "582af19be548ef1b2303d258657965d875a7d8ad42450cd502104e4277b84063",
    "d35": "044d7f44ed669fdd17a0b6927b9bf2f72291def07e35a195d792a505a6ed2aa4",
    "confirm": "5b9da589795802850bea3e2064179222e1d3171e13441ddd6d453611bd18dd0e",
}
ARCHIVE = {
    "d26/first.json": "3d7a5988244085bc0e3517e7816c0dd10035314fa5bb57f83743a4258cd6d3e0",
    "d26/mix.json": "f6296fa2a829f1db6f66187c9b95588ad301488bfb10247a69a36bc39fd5e664",
    "d26/second.json": "7dc32bb6bd1c2e5a14da29bf3992ec47f0851cefad640abe16c3ad0e1be8a5fe",
    "d27/first.json": "885aee56ffe90b749c1839bc5138a67a1dc3c49d1070cb658e2034066ba4e1bb",
    "d27/second.json": "475630d67661e505f718c9028d4d90225d395cfab26fd64050d50647fac4d07b",
    "d27/islands.json": "0d7bbacbb0f10db84c5128702b1bc47e939299607381b2d483afbc05f1f71ecd",
    "d28/first.json": "934014ee3484d1211e1b9fb48972ab6814066b8f78167586f2b2a6ad29a890cd",
    "d28/second.json": "261b6ac2da0e7720af1740a1be664dab68c6df48569c532bd6fd3995af92f62b",
    "d29/first.json": "ba5afa5b474afca3a2d6f36acf422581184dfccd8971b6c5e07a8b38d973a3d6",
    "d29/second.json": "5eedc9f9b0fe3d73dc995c986f4fb5afd0fc289975b9df27523e5318c2c626c7",
    "d30/first.json": "d09d320871b057b327f97236405d8426ee034838f3747b73ac041d368ff3bdef",
    "d30/second.json": "51811afbd5ff2bda0ed314ad11cb25654eb3a2d675d5edb729c2c7d940958757",
    "d31/first.json": "e5a54eea3d87001825f3985ded4dcf37d77ecd8692e36c935ee4baa397b53496",
    "d31/second.json": "0a3a1bbac3a97f80db294d6cd95481cd0db9b8ab41e0a9281ec21dd0c182c96e",
    "d31/confirm-first.json": "bfce653c39367a825c095829016f4837f6e8742ccfbd32db899f3dc2c77054b1",
    "d31/confirm-second.json": "273fffca038782da7950458df1a8624c5c0ba399f93f70fcef4c32e2804aedbc",
    "d32/first.json": "eac3b83ad39a00f5268e23ea72461101e6c92c438309d9270417db8d98cc55a2",
    "d32/second.json": "b0434d000daaa577ae256f7fd4e0e91bc750ef4b6b71042282896c0beeae6f28",
    "d32/confirm-first.json": "c2bd0ef289107293fefa7399d94a42a966ade7cafa76537779b513a4c0bd4552",
    "d32/confirm-second.json": "61e525fce069e1fbf7900dbe4e572103b222c1e4e4799efac64bdc551d1757b9",
    "d33/first.json": "ed6c2befa6eca1b3754dba150916bc83eb9c763c9906e2a92bf00e43ebb3ef9f",
    "d33/second.json": "60ea02d43c6dedd816da2cd0b122cc5a284bc7a630e7661435f7e46be2480087",
    "d34/first.json": "049e2786ac6060ee05341838ad12922a9d1079da0b587ec2cef3d11017673fad",
    "d34/second.json": "b379a474e021c149ad8fe66c1fdbe804e02ac1ee6d015f16646d874a21d79a69",
    "d35/first.json": "ce67608cad1969cd94e50100e8e6cb01e2313aaca21c5844527c026201c6cd1e",
    "d35/second.json": "c12d44a430525e2de7b276883498558a5c0847d96c40387d0df7e313d5e69271",
}


def reader_for(study, filename):
    """Return the reader whose source hash a recording recorded."""
    if study == "d32":
        return "d32"
    return "confirm" if filename.startswith("confirm-") else study


def matches_source(path, doc, current, *, study=None):
    """Allow a separate records directory while keeping the study and file pinned."""
    if doc["metadata"]["source"] == current:
        return True
    study = study or path.parent.name
    key = study + "/" + path.name
    reader = reader_for(study, path.name)
    if current != READERS.get(reader) or key not in ARCHIVE:
        return False
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE[key]:
        return False
    # The caller may have edited its in-memory copy. Keep types distinct.
    return json.dumps(doc, allow_nan=False) == json.dumps(
        json.loads(raw), allow_nan=False
    )
