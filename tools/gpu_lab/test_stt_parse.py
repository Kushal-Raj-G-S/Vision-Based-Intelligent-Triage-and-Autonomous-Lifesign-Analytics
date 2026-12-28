"""Unit tests for the transcript parsers. Run: python tools/gpu_lab/test_stt_parse.py"""
from stt_parse import drop_invented, parse_age, parse_confirm, parse_name, parse_sex, parse_yesno  # noqa: E402

fails = 0


def eq(label, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(("PASS " if ok else "FAIL ") + f"{label}: {got!r}" + ("" if ok else f"  (wanted {want!r})"))


# names
eq("plain", parse_name("Manoj Kumar"), "Manoj Kumar")
eq("my name is", parse_name("My name is Priya Sharma."), "Priya Sharma")
eq("I'm ... please", parse_name("I'm Aarav Mehta, please"), "Aarav Mehta")
eq("hello this is", parse_name("Hello, this is lakshmi narayanan"), "Lakshmi Narayanan")
eq("initials+apostrophe", parse_name("it's D'Souza"), "D'Souza")
eq("hyphen", parse_name("Anne-Marie"), "Anne-Marie")
eq("empty", parse_name("   "), None)
eq("filler only", parse_name("my name is"), None)
eq("initials", parse_name("My name is Kushal Raj G S."), "Kushal Raj G S")
eq("dotted initials", parse_name("Kushal Raj G.S."), "Kushal Raj G S")
eq("spelled", parse_name("K-U-S-H-A-L"), "Kushal")
eq("spelled with spaces", parse_name("k u s h a l"), "Kushal")
eq("spelled with dots", parse_name("K. U. S. H. A. L."), "Kushal")
eq("said and spelled", parse_name("Kushaal, K-U-S-H-A-L, Raj G S"), "Kushal Raj G S")
eq("double letter", parse_name("P R I Y double A"), "Priyaa")
eq("k for king", parse_name("K for king, U for umbrella, S for sun"), "Kus")
eq("trailing is", parse_name("Kushaal Rajji is"), "Kushaal Rajji")
eq("invented thank you", drop_invented("Thank you."), "")
eq("real sentence kept", drop_invented("I have a fever, thank you."), "I have a fever, thank you.")
eq("confirm yes", parse_confirm("Yes, that's right."), {"answer": "yes", "name": None})
eq("confirm no", parse_confirm("No, that's wrong."), {"answer": "no", "name": None})
eq("name was wrong", parse_confirm("My name was wrong"), {"answer": "no", "name": None})
eq("no + name", parse_confirm("No, it's Kushal."), {"answer": "no", "name": "Kushal"})
eq("no + spelled", parse_confirm("No, it's Kushal, K-U-S-H-A-L."), {"answer": "no", "name": "Kushal"})
eq("just the name", parse_confirm("Kushal Raj G S"), {"answer": None, "name": "Kushal Raj G S"})
eq("just letters", parse_confirm("k u s h a l"), {"answer": None, "name": "Kushal"})
eq("said and spelled in one word", parse_name("Kushal KUSHAL"), "Kushal")
eq("double initial kept", parse_name("Kushal S S"), "Kushal S S")
eq("chatter nearby", parse_confirm("What is this machine for?"), {"answer": None, "name": None})
eq("chatter with no", parse_confirm("No, you go there and wait."), {"answer": "no", "name": None})
eq("long name", parse_confirm("Venkata Naga Sai Lakshmi Prasanna"), {"answer": None, "name": "Venkata Naga Sai Lakshmi Prasanna"})
eq("say it again", parse_confirm("Let me say it again"), {"answer": None, "name": None})
eq("initials in one word", parse_name("Raj GS"), "Raj G S")
eq("initials glued on", parse_name("Proj.gs"), "Proj G S")
eq("Md stays", parse_name("Md Irfan"), "Md Irfan")
eq("instructions read back", drop_invented("The patient answers yes, or no.", "The patient answers yes, or no, or says"), "")
eq("list read back", drop_invented("Manoj Kumar, Priya Sharma, Aarav", "for example Manoj Kumar, Priya Sharma, Aarav Mehta"), "")
eq("real name in the list", drop_invented("Manoj Kumar", "for example Manoj Kumar, Priya Sharma"), "Manoj Kumar")
eq("repeating itself", drop_invented("Manoj Kumar, " + "Priya Sharma, " * 9), "")
eq("a long real complaint", drop_invented("I have pain in my chest and pain in my left arm since the morning"), "I have pain in my chest and pain in my left arm since the morning")
eq("very unsure", drop_invented("a very good person", "", 0.2), "")
# ages
eq("digits", parse_age("I am 34 years old"), (34, None))
eq("words", parse_age("thirty four"), (34, None))
eq("hyphen words", parse_age("sixty-one"), (61, None))
eq("teen", parse_age("seventeen"), (17, None))
eq("months", parse_age("six months"), (0, 6))
eq("nonsense", parse_age("banana"), (None, None))
eq("too old", parse_age("500"), (None, None))
# sex
eq("male", parse_sex("I'm male"), "male")
eq("female", parse_sex("female"), "female")
eq("woman", parse_sex("a woman"), "female")
eq("prefer not", parse_sex("I'd prefer not to say"), "unspecified")
eq("female beats male substring", parse_sex("female"), "female")
eq("unclear", parse_sex("hmm"), None)
# yes/no
eq("yes", parse_yesno("Yes, that's right"), "yes")
eq("no", parse_yesno("No that's wrong"), "no")
eq("no beats right", parse_yesno("no, that is not right"), "no")
eq("okay", parse_yesno("okay"), "yes")
eq("unclear", parse_yesno("maybe"), None)
print("ALL PASS" if not fails else f"{fails} FAILED")
raise SystemExit(1 if fails else 0)
