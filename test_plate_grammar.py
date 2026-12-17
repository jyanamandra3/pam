from plate_grammar import extract_indian_plate


test_inputs = [
    "IND TG 10 B 8009",
    "AP39KJ999",
    "ON GOVT DUTY DAP39RT8221",
    "NO TG 11D 2799",
    "INO TG 10 A 0327",
    "ETS08HG9779"
]


print("=" * 90)
print("INDIAN PLATE GRAMMAR TEST")
print("=" * 90)

for raw in test_inputs:

    result = extract_indian_plate(raw)

    print(
        f"INPUT  : {raw:<30} "
        f"OUTPUT : {result}"
    )

print("=" * 90)