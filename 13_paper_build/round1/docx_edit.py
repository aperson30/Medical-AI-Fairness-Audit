#!/usr/bin/env python3
"""Surgical text replacement inside a .docx, preserving all other parts byte-for-byte."""
import zipfile, shutil, sys, os

DOCX = 'supplement_src/Supplementary_Material_S1-S12.docx'

def apply(edits, docx=DOCX):
    zin = zipfile.ZipFile(docx)
    parts = {n: zin.read(n) for n in zin.namelist()}
    infos = zin.infolist(); zin.close()
    xml = parts['word/document.xml'].decode('utf8')
    for old, new in edits:
        n = xml.count(old)
        if n != 1:
            raise SystemExit(f'ABORT: {n} occurrences (need exactly 1) of:\n  {old[:120]}')
        xml = xml.replace(old, new)
        print(f'  ok  {old[:70]}...\n   -> {new[:70]}...')
    parts['word/document.xml'] = xml.encode('utf8')
    tmp = docx + '.tmp'
    zo = zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED)
    for i in infos:
        zo.writestr(i, parts[i.filename])
    zo.close(); shutil.move(tmp, docx)
    print(f'wrote {docx}')

if __name__ == '__main__':
    apply([
      ('primary protocol (203-image dark-skin test benign pool)',
       'primary intervention protocol (1,968-image dark-skin test set; 184-image benign cell, after the 200-image intervention pool is held out)'),
      ('the test benign pool is therefore ~163 images (vs. 203 in the primary protocol)',
       'the test benign pool is therefore ~163 images (vs. 184 in the primary intervention protocol)'),
    ])
