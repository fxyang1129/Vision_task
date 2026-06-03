from pypdf import PdfReader, PdfWriter
import sys
infile = 'main.pdf'
outfile = 'main_no_page5.pdf'
try:
    reader = PdfReader(infile)
except Exception as e:
    print('Failed to open', infile, e)
    sys.exit(2)
num = len(reader.pages)
print(f'Input pages: {num}')
if num < 5:
    print('Input has fewer than 5 pages; nothing to remove.')
    sys.exit(0)
writer = PdfWriter()
for i in range(num):
    if i == 4:
        print('Skipping page', i+1)
        continue
    writer.add_page(reader.pages[i])
with open(outfile, 'wb') as f:
    writer.write(f)
print('Wrote', outfile)
