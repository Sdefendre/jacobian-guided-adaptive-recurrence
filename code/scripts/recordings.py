"""Compatibility for published D2.6–D3.6 recordings after shared code changed."""

from hashlib import sha256
import json

# Verified against the published recordings. Pin each recording and the
# compatible reader's source hash. New runs must use their actual source.
READERS = {
    "d26": "56ff40ab0a5a80756b65ca0b1702548376bbc8ee52cf3a984195d5c06207a5ef",
    "d27": "a00aa02d1d74c340330172551674c52ba47caf890971e32c097bd3b1dd23d11f",
    "d28": "cac3fa32db6f620254c1721b0510a44b94ce5fb1d95d6b400a59f5a793116f15",
    "d29": "850f29945cb65363961219083ef8589bfd98f923c4077db789f27171cbf3ae6e",
    "d30": "76fbce9b01a40d7ef97a345b85eadb1799a46c073c970e0a199ecfdf5645a08e",
    "d31": "fab660a9f4b111e6943fd7d9417bf50f2c388be806f04d61fa0a595fede64999",
    "d32": "3f35792634decd07c915a15dd2db2c5a09caa451449c34bf0a1a5e00d6393dfa",
    "d33": "09d1f6412eabde58059fd42c3ef8843f44fd4ca140582c296a59058f3023124d",
    "d34": "8afd2e34c004570c151b7bb1143e049dccaeb41711954879516f85de05a22c0d",
    "d35": "afec1a66d9edfee146986c8c2192ca70e9a99289d1fcf0483293564931871b96",
    "d36": "5f7971e6ecff89b3c6fe6bda91a15497958d7b2825d7fbdef284738eb2b881fb",
    "confirm": "685ea945c10032e7c464b765182ed812df72d959d9a4ee58c6e066e3464959a7",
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
    "d36/first.json": "51fee138da109a1833b02a565c258d4435f9a70a520bea5888c5b6943fbefcd7",
    "d36/second.json": "9f5d589f019ccf5a19b38cd802278dff614df7f8c5f7d89cfa9a85cac9a32473",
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
