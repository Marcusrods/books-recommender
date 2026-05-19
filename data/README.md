# Data fetch

The notebook expects six CSVs from the Goodbooks-10k dataset in this folder.

## Source

[Goodbooks-10k on GitHub](https://github.com/zygmuntz/goodbooks-10k) by Zygmunt Zajac.

## Files needed

- `books.csv` - book metadata
- `ratings.csv` - user-book ratings (six million rows)
- `tags.csv` - tag dictionary
- `book_tags.csv` - which tags apply to which book, with counts
- `to_read.csv` - books users have marked as "to read" (implicit positive signal)
- `books_xml/` - optional, the basic notebook does not require this

## One-line fetch

```bash
cd data
curl -sL https://github.com/zygmuntz/goodbooks-10k/archive/refs/heads/master.tar.gz | tar xz --strip-components=1 goodbooks-10k-master/{books.csv,ratings.csv,tags.csv,book_tags.csv,to_read.csv}
```
