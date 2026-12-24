"""Read actual JPEG encoding parameters without decoding or external packages."""
from pathlib import Path
import hashlib
import struct


def inspect_jpeg(path):
    data = Path(path).read_bytes()
    if data[:2] != b'\xff\xd8' or data[-2:] != b'\xff\xd9':
        raise ValueError('Not a complete JPEG: '+str(path))
    result = {'quantization_tables': {}, 'progressive': False}
    pos = 2
    while pos < len(data):
        if data[pos] != 255:
            raise ValueError('Invalid JPEG marker')
        while data[pos] == 255:
            pos += 1
        marker = data[pos]
        pos += 1
        if marker in (0xd9, 0xda):
            break
        length = struct.unpack('>H', data[pos:pos+2])[0]
        block = data[pos+2:pos+length]
        pos += length
        if marker == 0xdb:
            k = 0
            while k < len(block):
                precision, idx = block[k] >> 4, block[k] & 15
                k += 1
                size = 64*(precision+1)
                vals = list(block[k:k+size]) if precision == 0 else list(struct.unpack('>64H', block[k:k+size]))
                result['quantization_tables'][str(idx)] = vals
                k += size
        elif marker in (0xc0, 0xc1, 0xc2):
            bits, h, w, channels = struct.unpack('>BHHB', block[:6])
            result.update(width=w, height=h, bits=bits, channels=channels, progressive=marker == 0xc2)
            result['components'] = [{'id':block[6+3*i], 'sampling_h':block[7+3*i] >> 4,
                                     'sampling_v':block[7+3*i] & 15, 'table':block[8+3*i]} for i in range(channels)]
        elif marker == 0xe0 and block[:5] == b'JFIF\0':
            result['jfif_version'] = list(block[5:7])
    tables = bytes(v for key in sorted(result['quantization_tables']) for v in result['quantization_tables'][key])
    result['tables_sha256'] = hashlib.sha256(tables).hexdigest()
    result['subsampling'] = '4:2:0' if [(c['sampling_h'],c['sampling_v']) for c in result['components']] == [(2,2),(1,1),(1,1)] else 'other'
    return result


def same_encoding(a, b):
    return all(a[k] == b[k] for k in ('width','height','bits','channels','progressive','components','quantization_tables'))
