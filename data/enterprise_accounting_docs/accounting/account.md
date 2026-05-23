\# Account



An Account represents a ledger used to record financial transactions in ERPNext.



Each account belongs to the Chart of Accounts hierarchy and is categorized under one of the following groups:



\- Assets

\- Liabilities

\- Equity

\- Income

\- Expenses



Accounts can exist as:



Group Accounts  

Used to organize other accounts within the hierarchy.



Ledger Accounts  

Used to record financial transactions.



Each account may contain attributes such as:



\- account\_name

\- account\_number

\- account\_type

\- parent\_account



When creating or updating accounts, ERPNext validates the account hierarchy to ensure consistency within the Chart of Accounts.

