"""Human approval: tools with side effects (saving to the shortlist) ask a person first.

An approver is any function `approve(request) -> bool`. The request says what is about to
happen, e.g. {"tool": "add_to_shortlist", "listing": {...}, "note": "..."}.

There is no auto-approve. If no approver is given, the action is refused.
In the terminal only y/yes saves. n/no, just Enter, or closing input (Ctrl-D/Ctrl-C) is a no.
An unclear answer is asked again, up to 3 times, then it's a no.
"""


def terminal_approve(request, input_fn=None, print_fn=None, max_asks=3):
    # looked up at call time (not as default arguments) so a replaced input/print is honoured
    input_fn = input_fn or input
    print_fn = print_fn or print
    listing = request.get("listing", {})
    print_fn("\n--- Approval needed ---")
    print_fn("Save this internship to your shortlist?")
    print_fn(f"  {listing.get('company', '?')}: {listing.get('title', '?')}")
    print_fn(f"  {', '.join(listing.get('locations', []))} | posted {listing.get('posted', '?')} | id {listing.get('id', '?')}")
    if request.get("note"):
        print_fn(f"  Note: {request['note']}")
    for _ in range(max_asks):
        try:
            answer = input_fn("Save it? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = "n"
        if answer in ("y", "yes"):
            print_fn("Approved.")
            return True
        if answer in ("", "n", "no"):
            print_fn("Not saved.")
            return False
        print_fn("Please type y or n.")
    print_fn("Not saved.")
    return False
