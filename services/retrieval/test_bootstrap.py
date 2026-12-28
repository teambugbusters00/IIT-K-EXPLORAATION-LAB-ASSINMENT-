"""Offline encryption integrity and chunk-order tests; never connects to Neon."""
import tempfile
import unittest
from pathlib import Path
from bundle_bootstrap import encrypt_chunks,decrypt_chunks,digest_file,CHUNK
class TestCrypto(unittest.TestCase):
    def test_roundtrip_and_tamper(self):
        with tempfile.TemporaryDirectory() as raw:
            p=Path(raw);src=p/'index.sqlite';src.write_bytes(b'x'*CHUNK+b'legal data')
            gen='a'*32;key=bytes(range(32));name='index.sqlite';size=src.stat().st_size;sha=digest_file(src)
            rows=list(encrypt_chunks(src,gen,name,key))
            self.assertEqual(len(rows),2)
            dst=p/'out'
            self.assertEqual(decrypt_chunks(dst,gen,name,size,sha,rows,key),2)
            self.assertEqual(digest_file(dst),sha)
            seq,nonce,cipher=rows[0]
            bad=[(seq,nonce,cipher[:-1]+bytes([cipher[-1]^1])),rows[1]]
            with self.assertRaises(Exception):decrypt_chunks(p/'tamper',gen,name,size,sha,bad,key)
            with self.assertRaises(Exception):decrypt_chunks(p/'reorder',gen,name,size,sha,rows[::-1],key)
            with self.assertRaises(Exception):decrypt_chunks(p/'wrongkey',gen,name,size,sha,rows,b'0'*32)
    def test_bad_filename(self):
        with tempfile.TemporaryDirectory() as raw:
            with self.assertRaises(ValueError):decrypt_chunks(Path(raw)/'out','a'*32,'../foo',1,'x'*64,[],b'0'*32)
if __name__=='__main__':unittest.main()
