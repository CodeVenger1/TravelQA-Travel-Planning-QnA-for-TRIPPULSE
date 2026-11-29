import csv
import json
import ast

# Define your input file and the name for the new file
input_tsv_file = '/Users/shatadeepde11/Downloads/tripcraft_7day - tripcraft_7day.tsv'
output_tsv_file = '/Users/shatadeepde11/Desktop/tripcraft_7day.tsv'

# Helper function to safely read the list data from a column
def parse_ref(val):
    if not val or val.strip() == "":
        return []
    try:
        return json.loads(val)
    except:
        try:
            return ast.literal_eval(val)
        except:
            return []

with open(input_tsv_file, mode='r', encoding='utf-8') as infile, \
     open(output_tsv_file, mode='w', encoding='utf-8', newline='') as outfile:
    
    reader = csv.DictReader(infile, delimiter='\t')
    
    # 1. Update the headers
    fieldnames = reader.fieldnames.copy()
    columns_to_remove = ['reference_information_1', 'reference_information_2', 'reference_information_3']
    
    # Remove the old columns from the header list
    for col in columns_to_remove:
        if col in fieldnames:
            fieldnames.remove(col)
            
    # Add the new merged column to the header list
    if 'reference_information' not in fieldnames:
        fieldnames.append('reference_information')
        
    # 2. Set up the writer
    # extrasaction='ignore' tells the writer to safely skip the old columns when saving the row
    writer = csv.DictWriter(outfile, fieldnames=fieldnames, delimiter='\t', extrasaction='ignore')
    writer.writeheader()
    
    for row in reader:
        # Extract the data from the old columns before they get ignored
        ref1 = parse_ref(row.get('reference_information_1', '[]'))
        ref2 = parse_ref(row.get('reference_information_2', '[]'))
        ref3 = parse_ref(row.get('reference_information_3', '[]'))
        
        # Combine them into a single list
        merged_list = ref1 + ref2 + ref3
        
        # Assign the merged data to the new column
        row['reference_information'] = json.dumps(merged_list)
        
        # Write the row (this automatically drops ref 1, 2, and 3)
        writer.writerow(row)

print(f"Successfully merged columns and removed the old ones. Saved to {output_tsv_file}")