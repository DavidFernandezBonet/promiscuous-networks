import os
wd = '/home/robertonetti/Desktop/vdnamic-main'
os.chdir(wd)

# read all files and folders in the working directory (wd)
files = os.listdir(wd)

# name of the file to be created
output_file = 'all_files.txt'

# save the list of all files in wd including the log file itself and the folders
with open(output_file, 'w') as f:
    for file in files:
        f.write(file + '\n')
    f.write('all_files.txt\n')
    f.write('GSEoutput.txt\n')
